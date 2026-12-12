// spmm_bench.cpp - Dense GEMM vs. CSR SpMM (sparse A x dense B) benchmark.
// ECSE 4320/6320 Track A, Project 2.
//
// One self-contained C++17 file. Build (see scripts/build.ps1 or CMakeLists.txt):
//   g++ -std=c++17 -O2 -fno-tree-vectorize -mavx2 -mfma -static -pthread src/spmm_bench.cpp -o build/spmm_bench.exe
// "-fno-tree-vectorize" keeps the *scalar* kernels scalar; the SIMD kernels use explicit AVX2/FMA intrinsics.
// On MinGW also add  -Wa,-muse-unaligned-vector-move  (works around MinGW's 16-byte stack alignment with AVX).
//
// Modes:
//   spmm_bench --info                      machine / build description
//   spmm_bench --test                      randomized correctness tests against a double-precision reference
//   spmm_bench --peak   --threads 1,2,4    FMA peak GFLOP/s
//   spmm_bench --stream --threads 1,2,4    memory bandwidth (read-only sum and triad)
//   spmm_bench --m 1024 --k 1024 --n 1024 --density 0.01 --kernels dense_simd,csr_simd --threads 1,2
//              [--structure uniform|banded|powerlaw] [--tile 64] [--dtile 128] [--blayout row|col]
//              [--part nnz|rows] [--pin spread|compact|none] [--reps 5] [--min-time 0.05] [--seed 1]
//              [--tag name] [--header]
// Output of benchmark modes: CSV rows on stdout (header with --header).

#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#ifndef BUILD_FLAGS
#define BUILD_FLAGS "unknown"
#endif

using std::size_t;
using std::string;
using std::vector;

// ----------------------------------------------------------------------------------------------
// Small utilities
// ----------------------------------------------------------------------------------------------
static double now_s() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

struct Rng {  // splitmix64: fast, reproducible across compilers/OSes
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 12345) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }  // [0,1)
    float val() {  // nonzero value in [-1,1]
        float v = (float)(2.0 * uni() - 1.0);
        return v == 0.0f ? 0.5f : v;
    }
};

// 64-byte aligned float buffer
struct FBuf {
    float* p = nullptr;
    size_t n = 0;
    FBuf() = default;
    explicit FBuf(size_t n_) { alloc(n_); }
    void alloc(size_t n_) {
        release();
        n = n_;
        p = (float*)_mm_malloc(std::max<size_t>(n, 16) * sizeof(float), 64);
        if (!p) { fprintf(stderr, "out of memory (%zu floats)\n", n); exit(2); }
        std::memset(p, 0, std::max<size_t>(n, 16) * sizeof(float));
    }
    void release() { if (p) _mm_free(p); p = nullptr; n = 0; }
    ~FBuf() { release(); }
    FBuf(const FBuf&) = delete;
    FBuf& operator=(const FBuf&) = delete;
    float& operator[](size_t i) { return p[i]; }
    const float& operator[](size_t i) const { return p[i]; }
};

static vector<string> split(const string& s, char sep) {
    vector<string> out;
    string cur;
    for (char c : s) {
        if (c == sep) { if (!cur.empty()) out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

// ----------------------------------------------------------------------------------------------
// CPU topology and thread pinning
// ----------------------------------------------------------------------------------------------
struct Topology {
    vector<vector<int>> cores;  // logical CPU ids grouped by physical core
    int logical = 0;
};

static Topology get_topology() {
    Topology t;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION) + 1);
    if (GetLogicalProcessorInformation(info.data(), &len)) {
        size_t cnt = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
        for (size_t i = 0; i < cnt; i++) {
            if (info[i].Relationship == RelationProcessorCore) {
                vector<int> c;
                for (int b = 0; b < 64; b++)
                    if (info[i].ProcessorMask & (((ULONG_PTR)1) << b)) c.push_back(b);
                t.cores.push_back(c);
            }
        }
    }
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    vector<std::pair<long, int>> ids;  // (package*4096+core_id, cpu)
    for (int c = 0; c < n; c++) {
        char path[256];
        long core = c, pkg = 0;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/core_id", c);
        if (FILE* f = fopen(path, "r")) { if (fscanf(f, "%ld", &core) != 1) core = c; fclose(f); }
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", c);
        if (FILE* f = fopen(path, "r")) { if (fscanf(f, "%ld", &pkg) != 1) pkg = 0; fclose(f); }
        ids.push_back({pkg * 4096 + core, c});
    }
    std::sort(ids.begin(), ids.end());
    for (size_t i = 0; i < ids.size(); i++) {
        if (i == 0 || ids[i].first != ids[i - 1].first) t.cores.push_back({});
        t.cores.back().push_back(ids[i].second);
    }
#endif
    if (t.cores.empty()) {
        unsigned n = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < n; i++) t.cores.push_back({(int)i});
    }
    for (auto& c : t.cores) t.logical += (int)c.size();
    return t;
}

// Order in which logical CPUs are handed to threads 0,1,2,...
//  spread : one thread per physical core first, then the SMT siblings
//  compact: fill both SMT siblings of a core before moving to the next core
static vector<int> cpu_order(const Topology& t, const string& pin) {
    vector<int> order;
    if (pin == "compact") {
        for (auto& c : t.cores) for (int x : c) order.push_back(x);
    } else {
        size_t maxs = 0;
        for (auto& c : t.cores) maxs = std::max(maxs, c.size());
        for (size_t s = 0; s < maxs; s++)
            for (auto& c : t.cores) if (s < c.size()) order.push_back(c[s]);
    }
    return order;
}

static void pin_current_thread(int cpu) {
    if (cpu < 0) return;
#ifdef _WIN32
    SetThreadAffinityMask(GetCurrentThread(), ((DWORD_PTR)1) << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

static void unpin_current_thread() {
#ifdef _WIN32
    DWORD_PTR proc = 0, sys = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys)) SetThreadAffinityMask(GetCurrentThread(), proc);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    for (long i = 0; i < n; i++) CPU_SET(i, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

// ----------------------------------------------------------------------------------------------
// Persistent thread pool (threads are created once per thread-count, not per kernel call,
// so thread creation cost is not timed). Thread 0 is the calling thread.
// ----------------------------------------------------------------------------------------------
class Pool {
public:
    Pool(int n, const vector<int>& cpus) : n_(n), cpus_(cpus) {
        pin_current_thread(cpu_for(0));
        for (int t = 1; t < n_; t++) th_.emplace_back([this, t] { worker(t); });
    }
    ~Pool() {
        quit_.store(true, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& t : th_) t.join();
        unpin_current_thread();
    }
    int size() const { return n_; }
    void run(const std::function<void(int)>& f) {
        if (n_ == 1) { f(0); return; }
        job_ = &f;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        f(0);
        int spins = 0;
        while (done_.load(std::memory_order_acquire) != n_ - 1) backoff(spins);
    }

private:
    int cpu_for(int t) const { return cpus_.empty() ? -1 : cpus_[t % cpus_.size()]; }
    static void backoff(int& spins) {
        if (++spins < 2000) _mm_pause();
        else std::this_thread::yield();
    }
    void worker(int t) {
        pin_current_thread(cpu_for(t));
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            uint64_t g;
            while ((g = gen_.load(std::memory_order_acquire)) == seen) backoff(spins);
            seen = g;
            if (quit_.load(std::memory_order_acquire)) return;
            (*job_)(t);
            done_.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    int n_;
    vector<int> cpus_;
    vector<std::thread> th_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> quit_{false};
    const std::function<void(int)>* job_ = nullptr;
};

// Split [0,n) into T contiguous chunks; chunk boundaries rounded to multiples of `align`.
static void split_range(int n, int T, int t, int align, int& lo, int& hi) {
    int units = (n + align - 1) / align;
    int ulo = (int)((long long)units * t / T), uhi = (int)((long long)units * (t + 1) / T);
    lo = std::min(n, ulo * align);
    hi = std::min(n, uhi * align);
}

// ----------------------------------------------------------------------------------------------
// Matrices
// ----------------------------------------------------------------------------------------------
struct Csr {
    int M = 0, K = 0;
    vector<int> rowptr, col;
    vector<float> val;
    long long nnz() const { return (long long)val.size(); }
};

// Dense row-major A (M x K) with explicit zeros -> CSR. This is the conversion whose cost is reported.
static void dense_to_csr(const float* A, int M, int K, Csr& S) {
    S.M = M; S.K = K;
    S.rowptr.assign((size_t)M + 1, 0);
    long long nnz = 0;
    for (int i = 0; i < M; i++) {  // pass 1: count
        const float* a = A + (size_t)i * K;
        int c = 0;
        for (int k = 0; k < K; k++) c += (a[k] != 0.0f);
        nnz += c;
        S.rowptr[i + 1] = (int)nnz;
    }
    S.col.resize((size_t)nnz);
    S.val.resize((size_t)nnz);
    for (int i = 0; i < M; i++) {  // pass 2: fill
        const float* a = A + (size_t)i * K;
        int p = S.rowptr[i];
        for (int k = 0; k < K; k++)
            if (a[k] != 0.0f) { S.col[p] = k; S.val[p] = a[k]; p++; }
    }
}

// Sparse pattern generators. Values are uniform in [-1,1] (never exactly 0).
//  uniform : every element nonzero with probability d
//  banded  : nonzeros only in a diagonal band of width ~2dK (in-band probability ~0.5): neighbouring rows
//            reuse the same B rows -> good cache locality
//  powerlaw: row i has expected nnz proportional to 1/(i+1) (heavy rows first): load-imbalance stress
static void gen_sparse_dense(FBuf& A, int M, int K, double d, const string& structure, uint64_t seed) {
    A.alloc((size_t)M * K);
    Rng r(seed);
    if (d <= 0) return;
    if (structure == "uniform") {
        for (size_t i = 0; i < (size_t)M * K; i++)
            if (r.uni() < d) A[i] = r.val();
    } else if (structure == "banded") {
        int w = (int)std::min<double>(K, std::max(1.0, std::round(2.0 * d * K)));
        double p = std::min(1.0, d * K / w);
        for (int i = 0; i < M; i++) {
            long c = (long)((double)i * K / M) - w / 2;
            c = std::max(0L, std::min<long>(c, (long)K - w));
            for (int k = (int)c; k < c + w; k++)
                if (r.uni() < p) A[(size_t)i * K + k] = r.val();
        }
    } else if (structure == "powerlaw") {
        vector<double> wgt(M);
        for (int i = 0; i < M; i++) wgt[i] = 1.0 / (i + 1);
        double target = d * M;  // sum of per-row probabilities
        double lo = 0, hi = 1e12;
        for (int it = 0; it < 200; it++) {  // bisection: sum min(1, s*w_i) = target
            double s = 0.5 * (lo + hi), sum = 0;
            for (int i = 0; i < M; i++) sum += std::min(1.0, s * wgt[i]);
            (sum < target ? lo : hi) = s;
        }
        for (int i = 0; i < M; i++) {
            double p = std::min(1.0, hi * wgt[i]);
            for (int k = 0; k < K; k++)
                if (r.uni() < p) A[(size_t)i * K + k] = r.val();
        }
    } else {
        fprintf(stderr, "unknown --structure %s (uniform|banded|powerlaw)\n", structure.c_str());
        exit(2);
    }
}

static void fill_random(FBuf& X, size_t n, uint64_t seed) {
    X.alloc(n);
    Rng r(seed);
    for (size_t i = 0; i < n; i++) X[i] = r.val();
}

static void transpose(const float* B, int K, int N, FBuf& Bt) {  // row-major KxN -> row-major NxK
    Bt.alloc((size_t)K * N);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < N; j++) Bt[(size_t)j * K + k] = B[(size_t)k * N + j];
}

// ----------------------------------------------------------------------------------------------
// Kernels.  C (M x N, row-major) = A (M x K) * B (K x N).  Every kernel zeroes/overwrites C itself.
// ----------------------------------------------------------------------------------------------
struct Problem {
    int M, K, N;
    const float* A;   // dense row-major M x K
    const float* B;   // row-major K x N
    const float* Bt;  // column-major B (= row-major N x K), may be null
    const Csr* S;
};

struct KOpts {
    int dtile = 128;      // dense GEMM cache block (KC = NC = dtile); 0 = no cache blocking
    int tile = 64;        // CSR SpMM column-tile width held in registers (multiple of 8, <= 64); 0 = whole row in memory
    bool bcol = false;    // B column-major
    bool part_nnz = true; // CSR thread partition by nnz (true) or by rows (false)
};

// ---- dense, scalar --------------------------------------------------------------------------
// naive i-j-k dot-product loop. Row-major B is walked down a column (stride N): cache-unfriendly.
static void dense_naive(const Problem& P, float* C, Pool& pool, const KOpts& o) {
    pool.run([&](int t) {
        int lo, hi;
        split_range(P.M, pool.size(), t, 1, lo, hi);
        for (int i = lo; i < hi; i++) {
            const float* a = P.A + (size_t)i * P.K;
            for (int j = 0; j < P.N; j++) {
                float s = 0;
                if (o.bcol) {
                    const float* b = P.Bt + (size_t)j * P.K;
                    for (int k = 0; k < P.K; k++) s += a[k] * b[k];
                } else {
                    for (int k = 0; k < P.K; k++) s += a[k] * P.B[(size_t)k * P.N + j];
                }
                C[(size_t)i * P.N + j] = s;
            }
        }
    });
}

// i-k-j loop: streams rows of B and C (unit stride). Scalar because of -fno-tree-vectorize.
static void dense_scalar(const Problem& P, float* C, Pool& pool, const KOpts&) {
    pool.run([&](int t) {
        int lo, hi;
        split_range(P.M, pool.size(), t, 1, lo, hi);
        for (int i = lo; i < hi; i++) {
            float* c = C + (size_t)i * P.N;
            for (int j = 0; j < P.N; j++) c[j] = 0;
            const float* a = P.A + (size_t)i * P.K;
            for (int k = 0; k < P.K; k++) {
                float av = a[k];
                const float* b = P.B + (size_t)k * P.N;
                for (int j = 0; j < P.N; j++) c[j] += av * b[j];
            }
        }
    });
}

// ---- dense, AVX2 ----------------------------------------------------------------------------
// Same i-k-j order as dense_scalar, 8-wide FMA, no blocking (C row loaded/stored every k).
static void dense_simd_ikj(const Problem& P, float* C, Pool& pool, const KOpts&) {
    const int N = P.N, N8 = N & ~7;
    pool.run([&](int t) {
        int lo, hi;
        split_range(P.M, pool.size(), t, 1, lo, hi);
        for (int i = lo; i < hi; i++) {
            float* c = C + (size_t)i * N;
            for (int j = 0; j < N; j++) c[j] = 0;
            const float* a = P.A + (size_t)i * P.K;
            for (int k = 0; k < P.K; k++) {
                __m256 av = _mm256_set1_ps(a[k]);
                const float* b = P.B + (size_t)k * N;
                int j = 0;
                for (; j < N8; j += 8)
                    _mm256_storeu_ps(c + j, _mm256_fmadd_ps(av, _mm256_loadu_ps(b + j), _mm256_loadu_ps(c + j)));
                for (; j < N; j++) c[j] += a[k] * b[j];
            }
        }
    });
}

// R x (8V) register-blocked micro-kernel: C[R][8V] += A[R][kc] * B[kc][8V]
template <int R, int V>
static inline void mk(const float* A, int lda, const float* B, int ldb, float* C, int ldc, int kc) {
    __m256 acc[R][V];
    for (int r = 0; r < R; r++)
        for (int v = 0; v < V; v++) acc[r][v] = _mm256_loadu_ps(C + (size_t)r * ldc + 8 * v);
    for (int k = 0; k < kc; k++) {
        __m256 b[V];
        for (int v = 0; v < V; v++) b[v] = _mm256_loadu_ps(B + (size_t)k * ldb + 8 * v);
        for (int r = 0; r < R; r++) {
            __m256 a = _mm256_broadcast_ss(A + (size_t)r * lda + k);
            for (int v = 0; v < V; v++) acc[r][v] = _mm256_fmadd_ps(a, b[v], acc[r][v]);
        }
    }
    for (int r = 0; r < R; r++)
        for (int v = 0; v < V; v++) _mm256_storeu_ps(C + (size_t)r * ldc + 8 * v, acc[r][v]);
}

template <int R>
static inline void dense_rowblock(const Problem& P, float* C, int i, int jc, int nc, int kc0, int kcl) {
    const float* A = P.A + (size_t)i * P.K + kc0;
    const float* B = P.B + (size_t)kc0 * P.N;
    float* Cb = C + (size_t)i * P.N;
    int j = jc, je = jc + nc;
    for (; j + 16 <= je; j += 16) mk<R, 2>(A, P.K, B + j, P.N, Cb + j, P.N, kcl);
    for (; j + 8 <= je; j += 8) mk<R, 1>(A, P.K, B + j, P.N, Cb + j, P.N, kcl);
    for (; j < je; j++)  // scalar column tail
        for (int r = 0; r < R; r++) {
            float s = Cb[(size_t)r * P.N + j];
            for (int k = 0; k < kcl; k++) s += A[(size_t)r * P.K + k] * B[(size_t)k * P.N + j];
            Cb[(size_t)r * P.N + j] = s;
        }
}

// Cache-blocked GEMM: B panel (KC x NC) stays in L1/L2 while all rows of this thread stream through it;
// 4x16 register micro-kernel (8 accumulators).
static void dense_simd(const Problem& P, float* C, Pool& pool, const KOpts& o) {
    const int KC = o.dtile > 0 ? o.dtile : std::max(1, P.K);
    const int NC = o.dtile > 0 ? o.dtile : std::max(1, P.N);
    pool.run([&](int t) {
        int lo, hi;
        split_range(P.M, pool.size(), t, 4, lo, hi);
        for (int i = lo; i < hi; i++) std::memset(C + (size_t)i * P.N, 0, sizeof(float) * P.N);
        for (int jc = 0; jc < P.N; jc += NC) {
            int nc = std::min(NC, P.N - jc);
            for (int kc = 0; kc < P.K; kc += KC) {
                int kcl = std::min(KC, P.K - kc);
                int i = lo;
                for (; i + 4 <= hi; i += 4) dense_rowblock<4>(P, C, i, jc, nc, kc, kcl);
                switch (hi - i) {
                    case 3: dense_rowblock<3>(P, C, i, jc, nc, kc, kcl); break;
                    case 2: dense_rowblock<2>(P, C, i, jc, nc, kc, kcl); break;
                    case 1: dense_rowblock<1>(P, C, i, jc, nc, kc, kcl); break;
                    default: break;
                }
            }
        }
    });
}

// ---- CSR SpMM -------------------------------------------------------------------------------
// Row range of thread t: equal row counts, or equal nnz (binary search on rowptr).
static void csr_rows_for(const Csr& S, int T, int t, bool by_nnz, int& lo, int& hi) {
    if (!by_nnz) { split_range(S.M, T, t, 1, lo, hi); return; }
    auto bound = [&](int tt) -> int {
        if (tt <= 0) return 0;
        if (tt >= T) return S.M;
        long long target = S.nnz() * tt / T;
        return (int)(std::lower_bound(S.rowptr.begin(), S.rowptr.end(), (int)target) - S.rowptr.begin());
    };
    lo = std::min(bound(t), S.M);
    hi = std::min(bound(t + 1), S.M);
    if (hi < lo) hi = lo;
}

// Scalar: for each nonzero A[i,k], C[i,:] += A[i,k] * B[k,:]  (row-major B).
// With column-major B (o.bcol): C[i,j] = sum_p val[p] * B[col[p], j] read with stride K (gather-like).
static void csr_scalar(const Problem& P, float* C, Pool& pool, const KOpts& o) {
    const Csr& S = *P.S;
    const int N = P.N;
    pool.run([&](int t) {
        int lo, hi;
        csr_rows_for(S, pool.size(), t, o.part_nnz, lo, hi);
        for (int i = lo; i < hi; i++) {
            float* c = C + (size_t)i * N;
            const int p0 = S.rowptr[i], p1 = S.rowptr[i + 1];
            if (o.bcol) {
                for (int j = 0; j < N; j++) {
                    const float* bt = P.Bt + (size_t)j * P.K;
                    float s = 0;
                    for (int p = p0; p < p1; p++) s += S.val[p] * bt[S.col[p]];
                    c[j] = s;
                }
            } else {
                for (int j = 0; j < N; j++) c[j] = 0;
                for (int p = p0; p < p1; p++) {
                    const float v = S.val[p];
                    const float* b = P.B + (size_t)S.col[p] * N;
                    for (int j = 0; j < N; j++) c[j] += v * b[j];
                }
            }
        }
    });
}

// AVX2 column tile of width 8V held in V registers across all nonzeros of the row.
template <int V>
static inline void csr_tile(const Csr& S, int p0, int p1, const float* B, int N, float* c, int j) {
    __m256 acc[V];
    for (int v = 0; v < V; v++) acc[v] = _mm256_setzero_ps();
    for (int p = p0; p < p1; p++) {
        __m256 a = _mm256_set1_ps(S.val[p]);
        const float* b = B + (size_t)S.col[p] * N + j;
        for (int v = 0; v < V; v++) acc[v] = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 8 * v), acc[v]);
    }
    for (int v = 0; v < V; v++) _mm256_storeu_ps(c + j + 8 * v, acc[v]);
}

static void csr_simd(const Problem& P, float* C, Pool& pool, const KOpts& o) {
    const Csr& S = *P.S;
    const int N = P.N, N8 = N & ~7, TW = o.tile;
    pool.run([&](int t) {
        int lo, hi;
        csr_rows_for(S, pool.size(), t, o.part_nnz, lo, hi);
        for (int i = lo; i < hi; i++) {
            float* c = C + (size_t)i * N;
            const int p0 = S.rowptr[i], p1 = S.rowptr[i + 1];
            int j = 0;
            if (TW == 0) {  // whole row: C row accumulated in memory (load+store per nonzero)
                for (int jj = 0; jj < N; jj++) c[jj] = 0;
                for (int p = p0; p < p1; p++) {
                    const float v = S.val[p];
                    const __m256 a = _mm256_set1_ps(v);
                    const float* b = P.B + (size_t)S.col[p] * N;
                    int jj = 0;
                    for (; jj < N8; jj += 8)
                        _mm256_storeu_ps(c + jj, _mm256_fmadd_ps(a, _mm256_loadu_ps(b + jj), _mm256_loadu_ps(c + jj)));
                    for (; jj < N; jj++) c[jj] += v * b[jj];
                }
                continue;
            }
            for (; j + TW <= N8; j += TW) {
                switch (TW) {
                    case 8: csr_tile<1>(S, p0, p1, P.B, N, c, j); break;
                    case 16: csr_tile<2>(S, p0, p1, P.B, N, c, j); break;
                    case 32: csr_tile<4>(S, p0, p1, P.B, N, c, j); break;
                    default: csr_tile<8>(S, p0, p1, P.B, N, c, j); break;  // 64
                }
            }
            for (; j < N8; j += 8) csr_tile<1>(S, p0, p1, P.B, N, c, j);
            for (; j < N; j++) {  // scalar column tail
                float s = 0;
                for (int p = p0; p < p1; p++) s += S.val[p] * P.B[(size_t)S.col[p] * N + j];
                c[j] = s;
            }
        }
    });
}

// ----------------------------------------------------------------------------------------------
// Kernel registry
// ----------------------------------------------------------------------------------------------
using KernelFn = void (*)(const Problem&, float*, Pool&, const KOpts&);
struct KernelInfo {
    const char* name;
    KernelFn fn;
    bool sparse;
    bool allows_bcol;
    bool uses_tile;   // csr tile
    bool uses_dtile;  // dense tile
};
static const KernelInfo KERNELS[] = {
    {"dense_naive", dense_naive, false, true, false, false},
    {"dense_scalar", dense_scalar, false, false, false, false},
    {"dense_simd_ikj", dense_simd_ikj, false, false, false, false},
    {"dense_simd", dense_simd, false, false, false, true},
    {"csr_scalar", csr_scalar, true, true, false, false},
    {"csr_simd", csr_simd, true, false, true, false},
};
static const KernelInfo* find_kernel(const string& n) {
    for (auto& k : KERNELS)
        if (n == k.name) return &k;
    return nullptr;
}

static bool valid_tile(int t) { return t == 0 || t == 8 || t == 16 || t == 32 || t == 64; }

// ----------------------------------------------------------------------------------------------
// Self-test: every kernel x threads x options against a double-precision reference with a
// rigorous per-element error bound  |C - Cd| <= 2*K*eps*(|A||B|)_ij + 1e-30.
// ----------------------------------------------------------------------------------------------
static bool check_csr_invariants(const Csr& S, const float* A, string& why) {
    if ((int)S.rowptr.size() != S.M + 1 || S.rowptr[0] != 0 || S.rowptr[S.M] != S.nnz()) { why = "rowptr ends"; return false; }
    for (int i = 0; i < S.M; i++) {
        if (S.rowptr[i + 1] < S.rowptr[i]) { why = "rowptr not monotone"; return false; }
        for (int p = S.rowptr[i]; p < S.rowptr[i + 1]; p++) {
            if (S.col[p] < 0 || S.col[p] >= S.K) { why = "col out of range"; return false; }
            if (p > S.rowptr[i] && S.col[p] <= S.col[p - 1]) { why = "cols not strictly increasing"; return false; }
            if (S.val[p] == 0.0f) { why = "explicit zero stored"; return false; }
            if (A[(size_t)i * S.K + S.col[p]] != S.val[p]) { why = "value mismatch"; return false; }
        }
    }
    long long dense_nnz = 0;
    for (size_t i = 0; i < (size_t)S.M * S.K; i++) dense_nnz += (A[i] != 0.0f);
    if (dense_nnz != S.nnz()) { why = "nnz mismatch (round trip)"; return false; }
    return true;
}

static int run_tests(const Topology& topo) {
    struct Shape { int M, K, N; };
    vector<Shape> shapes = {{1, 1, 1}, {4, 16, 16}, {3, 5, 7}, {33, 17, 65}, {5, 300, 9}, {64, 64, 64},
                            {128, 96, 130}, {7, 1, 40}, {1, 50, 1}, {100, 100, 8}};
    Rng rr(2024);
    for (int i = 0; i < 12; i++) shapes.push_back({1 + (int)(rr.next() % 90), 1 + (int)(rr.next() % 90), 1 + (int)(rr.next() % 90)});
    const double dens[] = {0.0, 0.01, 0.1, 0.5, 1.0};
    const char* structs[] = {"uniform", "banded", "powerlaw"};
    const int threads[] = {1, 2, 3, 4};
    const int dtiles[] = {0, 16, 64, 256};
    const int tiles[] = {0, 8, 16, 32, 64};
    vector<int> order = cpu_order(topo, "spread");
    long long checks = 0, fails = 0;
    int case_id = 0;
    for (auto& sh : shapes) {
        for (double d : dens) {
            for (const char* st : structs) {
                case_id++;
                FBuf A, B, Bt;
                gen_sparse_dense(A, sh.M, sh.K, d, st, 100 + case_id);
                fill_random(B, (size_t)sh.K * sh.N, 200 + case_id);
                transpose(B.p, sh.K, sh.N, Bt);
                Csr S;
                dense_to_csr(A.p, sh.M, sh.K, S);
                string why;
                checks++;
                if (!check_csr_invariants(S, A.p, why)) {
                    fails++;
                    printf("FAIL csr invariants %dx%d d=%g %s: %s\n", sh.M, sh.K, d, st, why.c_str());
                }
                vector<double> Cd((size_t)sh.M * sh.N, 0.0), Cabs((size_t)sh.M * sh.N, 0.0);
                for (int i = 0; i < sh.M; i++)
                    for (int k = 0; k < sh.K; k++) {
                        double a = A[(size_t)i * sh.K + k];
                        if (a == 0) continue;
                        for (int j = 0; j < sh.N; j++) {
                            double b = B[(size_t)k * sh.N + j];
                            Cd[(size_t)i * sh.N + j] += a * b;
                            Cabs[(size_t)i * sh.N + j] += std::fabs(a * b);
                        }
                    }
                Problem P{sh.M, sh.K, sh.N, A.p, B.p, Bt.p, &S};
                FBuf C((size_t)sh.M * sh.N);
                auto verify = [&](const string& label) {
                    checks++;
                    for (size_t x = 0; x < (size_t)sh.M * sh.N; x++) {
                        double bound = 2.0 * (sh.K + 2) * 5.96e-8 * Cabs[x] + 1e-30;
                        if (!(std::fabs((double)C[x] - Cd[x]) <= bound)) {
                            fails++;
                            printf("FAIL %s shape %dx%dx%d d=%g %s at %zu: got %.9g want %.9g\n", label.c_str(), sh.M, sh.K,
                                   sh.N, d, st, x, C[x], Cd[x]);
                            return;
                        }
                    }
                };
                for (int T : threads) {
                    Pool pool(T, order);
                    for (auto& k : KERNELS) {
                        for (int bc = 0; bc < (k.allows_bcol ? 2 : 1); bc++)
                            for (int part = 0; part < (k.sparse ? 2 : 1); part++) {
                                vector<int> tv = {0};
                                if (k.uses_tile) tv.assign(std::begin(tiles), std::end(tiles));
                                if (k.uses_dtile) tv.assign(std::begin(dtiles), std::end(dtiles));
                                for (int tl : tv) {
                                    KOpts o;
                                    o.bcol = bc == 1;
                                    o.part_nnz = part == 0;
                                    o.tile = k.uses_tile ? tl : 64;
                                    o.dtile = k.uses_dtile ? tl : 128;
                                    for (size_t x = 0; x < C.n; x++) C[x] = 12345.0f;  // poison: kernel must overwrite
                                    k.fn(P, C.p, pool, o);
                                    char lab[160];
                                    snprintf(lab, sizeof lab, "%s T=%d bcol=%d part=%s tile=%d", k.name, T, bc,
                                             part == 0 ? "nnz" : "rows", tl);
                                    verify(lab);
                                }
                            }
                    }
                }
            }
        }
    }
    printf("self-test: %lld checks, %lld failures -> %s\n", checks, fails, fails ? "FAILED" : "PASSED");
    return fails ? 1 : 0;
}

// ----------------------------------------------------------------------------------------------
// Peak FLOPs and bandwidth microbenchmarks
// ----------------------------------------------------------------------------------------------
static volatile float g_sink;
static volatile float g_seed = 1.0f;

static double fma_peak(Pool& pool, double seconds) {
    const long long iters = 20000000LL;
    std::atomic<int> dummy{0};
    auto body = [&](int) {
        // Distinct start values read through a volatile: otherwise the compiler proves the 12 chains are
        // identical, computes ONE chain and adds it up 12 times (it did exactly that in my first version).
        float init[12];
        for (int q = 0; q < 12; q++) init[q] = g_seed + 0.01f * q;
        __m256 a0 = _mm256_set1_ps(init[0]), a1 = _mm256_set1_ps(init[1]), a2 = _mm256_set1_ps(init[2]),
               a3 = _mm256_set1_ps(init[3]), a4 = _mm256_set1_ps(init[4]), a5 = _mm256_set1_ps(init[5]),
               a6 = _mm256_set1_ps(init[6]), a7 = _mm256_set1_ps(init[7]), a8 = _mm256_set1_ps(init[8]),
               a9 = _mm256_set1_ps(init[9]), a10 = _mm256_set1_ps(init[10]), a11 = _mm256_set1_ps(init[11]);
        const __m256 m = _mm256_set1_ps(0.9999999f), c = _mm256_set1_ps(1e-7f);
        for (long long i = 0; i < iters; i++) {
            a0 = _mm256_fmadd_ps(a0, m, c); a1 = _mm256_fmadd_ps(a1, m, c); a2 = _mm256_fmadd_ps(a2, m, c);
            a3 = _mm256_fmadd_ps(a3, m, c); a4 = _mm256_fmadd_ps(a4, m, c); a5 = _mm256_fmadd_ps(a5, m, c);
            a6 = _mm256_fmadd_ps(a6, m, c); a7 = _mm256_fmadd_ps(a7, m, c); a8 = _mm256_fmadd_ps(a8, m, c);
            a9 = _mm256_fmadd_ps(a9, m, c); a10 = _mm256_fmadd_ps(a10, m, c); a11 = _mm256_fmadd_ps(a11, m, c);
        }
        __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                                 _mm256_add_ps(_mm256_add_ps(a4, a5), _mm256_add_ps(a6, a7)));
        s = _mm256_add_ps(s, _mm256_add_ps(_mm256_add_ps(a8, a9), _mm256_add_ps(a10, a11)));
        float out[8];
        _mm256_storeu_ps(out, s);
        g_sink = out[0];
        dummy.fetch_add(1);
    };
    double best = 0;
    double t_end = now_s() + seconds;
    do {
        double t0 = now_s();
        pool.run(body);
        double t = now_s() - t0;
        best = std::max(best, (double)pool.size() * iters * 12 * 8 * 2 / t / 1e9);
    } while (now_s() < t_end);
    return best;
}

// Returns GB/s (decimal). kind: "read" = sum of one array; "triad" = a = b + s*c (3 arrays counted).
static double stream_bw(Pool& pool, const string& kind, size_t n, int reps) {
    FBuf a(n), b(n), c(n);
    pool.run([&](int t) {  // first touch by the owning thread
        int lo, hi;
        split_range((int)(n / 8), pool.size(), t, 1, lo, hi);
        for (size_t i = (size_t)lo * 8; i < (size_t)hi * 8; i++) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.5f; }
    });
    double best = 1e30;
    vector<float> part(64, 0.f);
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        pool.run([&](int t) {
            int lo, hi;
            split_range((int)(n / 8), pool.size(), t, 1, lo, hi);
            if (kind == "read") {
                __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
                size_t i = (size_t)lo * 8, e = (size_t)hi * 8;
                for (; i + 32 <= e; i += 32) {
                    s0 = _mm256_add_ps(s0, _mm256_load_ps(a.p + i));
                    s1 = _mm256_add_ps(s1, _mm256_load_ps(a.p + i + 8));
                    s2 = _mm256_add_ps(s2, _mm256_load_ps(a.p + i + 16));
                    s3 = _mm256_add_ps(s3, _mm256_load_ps(a.p + i + 24));
                }
                for (; i < e; i += 8) s0 = _mm256_add_ps(s0, _mm256_load_ps(a.p + i));
                float out[8];
                _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
                part[t] = out[0];
            } else {
                const __m256 s = _mm256_set1_ps(3.0f);
                for (size_t i = (size_t)lo * 8; i < (size_t)hi * 8; i += 8)
                    _mm256_store_ps(a.p + i, _mm256_fmadd_ps(s, _mm256_load_ps(c.p + i), _mm256_load_ps(b.p + i)));
            }
        });
        best = std::min(best, now_s() - t0);
    }
    g_sink = part[0] + a[n / 2];
    double bytes = (kind == "read" ? 1.0 : 3.0) * n * sizeof(float);
    return bytes / best / 1e9;
}

// ----------------------------------------------------------------------------------------------
// Benchmark driver
// ----------------------------------------------------------------------------------------------
static const char* CSV_HEADER =
    "tag,kernel,M,K,N,density_target,density_actual,structure,nnz,threads,pin,tile,dtile,blayout,part,reps,iters,"
    "t_med_s,t_min_s,t_max_s,gflops_useful,gflops_dense_equiv,bytes_lo,bytes_hi,ai_lo,ai_hi,gbps_lo,rel_err,ok,"
    "conv_s,ref_kernel,seed";

struct Args {
    string mode = "bench";
    int M = 512, K = 512, N = 512;
    double density = 0.01;
    string structure = "uniform";
    vector<string> kernels = {"dense_simd", "csr_simd"};
    vector<int> threads = {1};
    vector<int> tiles = {64};
    vector<int> dtiles = {128};
    string blayout = "row";
    string part = "nnz";
    string pin = "spread";
    int reps = 5;
    double min_time = 0.05;
    uint64_t seed = 1;
    string tag = "run";
    bool header = false;
    int stream_mb = 64;
    double peak_s = 1.0;
};

static vector<int> parse_ints(const string& s) {
    vector<int> v;
    for (auto& x : split(s, ',')) v.push_back(std::atoi(x.c_str()));
    return v;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        string k = argv[i];
        auto val = [&]() -> string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(2); }
            return argv[++i];
        };
        if (k == "--info") a.mode = "info";
        else if (k == "--test") a.mode = "test";
        else if (k == "--peak") a.mode = "peak";
        else if (k == "--stream") a.mode = "stream";
        else if (k == "--header") a.header = true;
        else if (k == "--m") a.M = std::atoi(val().c_str());
        else if (k == "--k") a.K = std::atoi(val().c_str());
        else if (k == "--n") a.N = std::atoi(val().c_str());
        else if (k == "--size") { a.M = a.K = a.N = std::atoi(val().c_str()); }
        else if (k == "--density") a.density = std::atof(val().c_str());
        else if (k == "--structure") a.structure = val();
        else if (k == "--kernels") a.kernels = split(val(), ',');
        else if (k == "--threads") a.threads = parse_ints(val());
        else if (k == "--tile") a.tiles = parse_ints(val());
        else if (k == "--dtile") a.dtiles = parse_ints(val());
        else if (k == "--blayout") a.blayout = val();
        else if (k == "--part") a.part = val();
        else if (k == "--pin") a.pin = val();
        else if (k == "--reps") a.reps = std::max(1, std::atoi(val().c_str()));
        else if (k == "--min-time") a.min_time = std::atof(val().c_str());
        else if (k == "--seed") a.seed = std::strtoull(val().c_str(), nullptr, 10);
        else if (k == "--tag") a.tag = val();
        else if (k == "--stream-mb") a.stream_mb = std::atoi(val().c_str());
        else if (k == "--peak-seconds") a.peak_s = std::atof(val().c_str());
        else if (k == "--help" || k == "-h") {
            printf("see the comment at the top of src/spmm_bench.cpp\n");
            exit(0);
        } else { fprintf(stderr, "unknown argument %s\n", k.c_str()); exit(2); }
    }
    if (a.M < 1 || a.K < 1 || a.N < 1) { fprintf(stderr, "sizes must be >= 1\n"); exit(2); }
    if (a.blayout != "row" && a.blayout != "col") { fprintf(stderr, "--blayout row|col\n"); exit(2); }
    if (a.part != "nnz" && a.part != "rows") { fprintf(stderr, "--part nnz|rows\n"); exit(2); }
    if (a.pin != "spread" && a.pin != "compact" && a.pin != "none") { fprintf(stderr, "--pin spread|compact|none\n"); exit(2); }
    for (int t : a.tiles) if (!valid_tile(t)) { fprintf(stderr, "--tile must be 0,8,16,32,64\n"); exit(2); }
    for (int t : a.threads) if (t < 1 || t > 64) { fprintf(stderr, "--threads must be 1..64\n"); exit(2); }
    return a;
}

static void print_info(const Topology& topo) {
    printf("compiler: %s\n", __VERSION__);
    printf("build_flags: %s\n", BUILD_FLAGS);
    __builtin_cpu_init();
    printf("cpu_supports_avx2: %d\ncpu_supports_fma: %d\n", __builtin_cpu_supports("avx2") ? 1 : 0,
           __builtin_cpu_supports("fma") ? 1 : 0);
    printf("physical_cores: %zu\nlogical_cpus: %d\n", topo.cores.size(), topo.logical);
    printf("core_map:");
    for (auto& c : topo.cores) {
        printf(" [");
        for (size_t i = 0; i < c.size(); i++) printf(i ? " %d" : "%d", c[i]);
        printf("]");
    }
    printf("\nspread_order:");
    for (int x : cpu_order(topo, "spread")) printf(" %d", x);
    printf("\ncompact_order:");
    for (int x : cpu_order(topo, "compact")) printf(" %d", x);
    printf("\n");
}

struct Timing { double med, mn, mx; int iters; };

static Timing time_kernel(const std::function<void()>& f, int reps, double min_time) {
    f();  // warm-up (page faults, caches, branch predictors)
    double t0 = now_s();
    f();
    double one = std::max(1e-7, now_s() - t0);
    int iters = (int)std::min(100000.0, std::max(1.0, std::ceil(min_time / one)));
    vector<double> ts;
    for (int r = 0; r < reps; r++) {
        double s = now_s();
        for (int it = 0; it < iters; it++) f();
        ts.push_back((now_s() - s) / iters);
    }
    std::sort(ts.begin(), ts.end());
    double med = ts.size() % 2 ? ts[ts.size() / 2] : 0.5 * (ts[ts.size() / 2 - 1] + ts[ts.size() / 2]);
    return {med, ts.front(), ts.back(), iters};
}

static int run_bench(const Args& a, const Topology& topo) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        fprintf(stderr, "This CPU lacks AVX2/FMA; the SIMD kernels cannot run.\n");
        return 3;
    }
    vector<const KernelInfo*> ks;
    for (auto& n : a.kernels) {
        const KernelInfo* k = find_kernel(n);
        if (!k) { fprintf(stderr, "unknown kernel %s\n", n.c_str()); return 2; }
        if (a.blayout == "col" && !k->allows_bcol) { fprintf(stderr, "kernel %s does not support --blayout col\n", n.c_str()); return 2; }
        ks.push_back(k);
    }
    const int M = a.M, K = a.K, N = a.N;
    vector<int> order = a.pin == "none" ? vector<int>() : cpu_order(topo, a.pin);
    int maxT = *std::max_element(a.threads.begin(), a.threads.end());

    FBuf A, B, Bt;
    gen_sparse_dense(A, M, K, a.density, a.structure, a.seed);
    fill_random(B, (size_t)K * N, a.seed + 7777);
    if (a.blayout == "col") transpose(B.p, K, N, Bt);

    // dense -> CSR conversion (timed, single thread, best of 3)
    Csr S;
    double conv = 1e30;
    for (int r = 0; r < 3; r++) {
        double t0 = now_s();
        dense_to_csr(A.p, M, K, S);
        conv = std::min(conv, now_s() - t0);
    }
    const long long nnz = S.nnz();
    const double dens_actual = (double)nnz / ((double)M * K);
    long long touched = 0;  // columns of A with >=1 nonzero = rows of B actually needed
    {
        vector<char> used(K, 0);
        for (int c : S.col) used[c] = 1;
        for (char u : used) touched += u;
    }

    Problem P{M, K, N, A.p, B.p, Bt.p, &S};

    // Reference result (computed by a kernel validated in --test; the cheaper of the two).
    FBuf Cref((size_t)M * N);
    const char* ref_name;
    {
        Pool pool(maxT, order);
        KOpts o;
        if ((double)nnz * 4 < (double)M * K) { o.tile = 0; csr_simd(P, Cref.p, pool, o); ref_name = "csr_simd"; }
        else { o.dtile = 128; dense_simd(P, Cref.p, pool, o); ref_name = "dense_simd"; }
    }
    double refmax = 0;
    for (size_t x = 0; x < Cref.n; x++) refmax = std::max(refmax, (double)std::fabs(Cref[x]));

    if (a.header) printf("%s\n", CSV_HEADER);
    FBuf C((size_t)M * N);
    for (int T : a.threads) {
        Pool pool(T, order);
        for (auto* k : ks) {
            vector<int> tv = {-1};
            if (k->uses_tile) tv = a.tiles;
            if (k->uses_dtile) tv = a.dtiles;
            for (int tl : tv) {
                KOpts o;
                o.bcol = a.blayout == "col";
                o.part_nnz = a.part == "nnz";
                if (k->uses_tile) o.tile = tl;
                if (k->uses_dtile) o.dtile = tl;
                for (size_t x = 0; x < C.n; x++) C[x] = NAN;
                Timing tm = time_kernel([&] { k->fn(P, C.p, pool, o); }, a.reps, a.min_time);
                double err = 0;
                bool finite = true;
                for (size_t x = 0; x < C.n; x++) {
                    if (!std::isfinite(C[x])) { finite = false; break; }
                    err = std::max(err, (double)std::fabs(C[x] - Cref[x]));
                }
                double rel = finite ? err / std::max(1e-30, refmax) : INFINITY;
                if (refmax == 0) rel = finite ? err : INFINITY;
                bool ok = finite && rel <= 1e-4;

                const double dense_flops = 2.0 * M * N * (double)K;
                const double useful = k->sparse ? 2.0 * nnz * N : dense_flops;
                double blo, bhi;
                if (k->sparse) {
                    double meta = 8.0 * nnz + 4.0 * (M + 1);
                    blo = meta + 4.0 * touched * N + 4.0 * M * N;
                    bhi = meta + 4.0 * nnz * N + 4.0 * M * N;
                } else {
                    blo = bhi = 4.0 * ((double)M * K + (double)K * N + (double)M * N);
                }
                const char* part = k->sparse ? a.part.c_str() : "rows";
                printf("%s,%s,%d,%d,%d,%.6g,%.6g,%s,%lld,%d,%s,%d,%d,%s,%s,%d,%d,%.6e,%.6e,%.6e,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,"
                       "%.6g,%.3e,%d,%.6e,%s,%llu\n",
                       a.tag.c_str(), k->name, M, K, N, a.density, dens_actual, a.structure.c_str(), nnz, T, a.pin.c_str(),
                       k->uses_tile ? o.tile : -1, k->uses_dtile ? o.dtile : -1, a.blayout.c_str(), part, a.reps, tm.iters,
                       tm.med, tm.mn, tm.mx, useful / tm.med / 1e9, dense_flops / tm.med / 1e9, blo, bhi,
                       useful / blo, useful / bhi, blo / tm.med / 1e9, rel, ok ? 1 : 0, conv, ref_name,
                       (unsigned long long)a.seed);
                fflush(stdout);
                if (!ok) fprintf(stderr, "WARNING: %s result differs from reference (rel err %.3e)\n", k->name, rel);
            }
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    Topology topo = get_topology();
    if (a.mode == "info") { print_info(topo); return 0; }
    if (a.mode == "test") { print_info(topo); return run_tests(topo); }
    if (a.mode == "peak" || a.mode == "stream") {
        if (a.header) printf("%s\n", CSV_HEADER);
        vector<int> order = a.pin == "none" ? vector<int>() : cpu_order(topo, a.pin);
        for (int T : a.threads) {
            Pool pool(T, order);
            if (a.mode == "peak") {
                double g = fma_peak(pool, a.peak_s);
                printf("%s,fma_peak,0,0,0,0,0,none,0,%d,%s,-1,-1,row,rows,1,1,0,0,0,%.6g,%.6g,0,0,0,0,0,0,1,0,none,0\n",
                       a.tag.c_str(), T, a.pin.c_str(), g, g);
            } else {
                size_t n = ((size_t)a.stream_mb * 1024 * 1024 / sizeof(float)) & ~(size_t)31;
                for (const char* kind : {"read", "triad"}) {
                    double bw = stream_bw(pool, kind, n, a.reps);
                    printf("%s,stream_%s,0,0,0,0,0,none,0,%d,%s,-1,-1,row,rows,%d,1,0,0,0,0,0,%.6g,0,0,0,%.6g,0,1,0,none,0\n",
                           a.tag.c_str(), kind, T, a.pin.c_str(), a.reps, (kind[0] == 'r' ? 1.0 : 3.0) * n * 4, bw);
                }
            }
            fflush(stdout);
        }
        return 0;
    }
    return run_bench(a, topo);
}
