# Dense vs. Sparse Matrix Multiplication: Report

**Course:** ECSE 4320/6320 Advanced Computer Systems, Track A Project 2  **Author:** `Marie Morales`  **Date:** 12/11/2026


## 0. AI-use note

**Tools:** Claude (Anthropic), in a chat/coding session.

**What it generated:** the benchmark program (`src/spmm_bench.cpp`: dense and CSR kernels, thread pool, matrix
generators, self-test, peak/bandwidth tests), the build script, the experiment runner, the parser and plotting scripts,
the PowerShell environment script, the repository layout, and a draft of this report written from my results.

**What I did myself:**
- I wrote my own predictions in `HYPOTHESES.md` before running anything; they are in the commit before the results commit.
- I built the program on my laptop with CLion's bundled MinGW (GCC 15.2), ran the self-test (29,370 checks, PASSED) and ran every experiment myself.
- The first two builds failed on my machine and the build script had to be fixed: (1) PowerShell broke the quoting of
  the build-flags string passed with `-D`; (2) GCC 15's static runtime libraries would not link with `-static -pthread`
  (undefined `__intrinsic_setjmpex` / `__ms_vsnprintf`). The build script now tries a fully static link first and
  falls back to static libstdc++/libgcc with the pthread DLL next to the .exe, which is what my build used (`data/env/build.txt`).
- recomputed the dense_simd GFLOP/s at 512³ from its time: 2 × 512³ ÷ 9.3 ms = 28.9 GFLOP/s, which matches the table. 
- I also watched Resource Monitor during a 2-thread run and saw 2 of the 4 logical processors, one per core, at about 100%. 
- With 1 thread, only one was busy.
- I read each results section, checked the numbers against `data/processed/tables.md`, and corrected the wording where it did not match what I understood or what the data showed.

**Pitfalls found while the code was being developed (verified, not just claimed):**
- The first version of the FMA peak test reported about 1.5× too much on the development machine: all 12 accumulator
  chains started from the same value, so the compiler proved they were identical, computed one chain and added it up
  12 times (visible in the disassembly). Fixed by giving each chain a different start value read through a `volatile`.
  My measured 2-thread peak (104.5 GFLOP/s) now matches the hand calculation 2 cores × 3.3 GHz × 16 FLOP/cycle = 105.6.
- With modern GCC, `-O2`/`-O3` auto-vectorize simple loops, so a "scalar" baseline can secretly be SIMD. The main
  build uses `-fno-tree-vectorize`; Section 4 shows what happens without it.


## 1. Methodology

| Item | Value |
|---|---|
| Machine | HP Laptop 17z-cp000, AMD Athlon Gold 3150U (Zen, 2 cores / 4 threads, 2.4 GHz base, up to 3.3 GHz boost), 10 GB RAM (4 GB + 8 GB DDR4 running at 2400 MT/s) |
| Caches | L1d 32 KiB and L2 512 KiB per core, L3 4 MiB shared (`data/env/environment.txt`) |
| OS | Windows 11 Home, build 22631 |
| Compiler / flags | MinGW g++ 15.2.0 (CLion 2026.2.3); `-O3 -fno-tree-vectorize -std=c++17 -mavx2 -mfma -Wa,-muse-unaligned-vector-move -static-libgcc -static-libstdc++`; auto-vec comparison binary: same without `-fno-tree-vectorize` |
| Data type / layout | 32-bit float; A, B, C row-major (B column-major only in the layout test); CSR with 32-bit indices |
| SMT / pinning | 2 cores × 2 SMT threads; core map from Windows `[0 1] [2 3]`; threads pinned with `SetThreadAffinityMask`, one per physical core first (CPUs 0, 2, then 1, 3) |
| Frequency policy | Windows power plan "HP Recommended" (min processor state 5%, max 100%, boost allowed); on AC power |
| Repetitions | quick profile: 1 warm-up, then 3 repetitions of ≥ 0.05 s each; median reported. Median spread (max − min)/median across repetitions: 3.8%; 15 of 283 configurations had more than 20% |
| Correctness | `--test`: 29,370 checks against a double-precision reference with a rounding-error bound, CSR invariants, dense→CSR round trip: PASSED. Every benchmark result also compared with a reference: 283/283 OK, max relative error 1.9e-7 |
| Matrices | values uniform in [−1, 1], fixed seed; uniform random sparsity unless stated |

FLOP counts: dense 2·M·N·K; CSR 2·nnz·N ("useful" FLOPs). Bytes for arithmetic intensity: dense 4(MK + KN + MN);
CSR best case 8·nnz + 4(M+1) + 4·(rows of B needed)·N + 4·M·N, worst case uses 4·nnz·N for B (no reuse).
Windows has no perf, so I had no hardware cache counters; cache behaviour is inferred from working-set sweeps.

## 2. Hypotheses and outcome

| H | My prediction (from HYPOTHESES.md) | Outcome |
|---|---|---|
| H1 | SIMD speeds up dense a lot; CSR gains less (irregular access) | **Matched.** 512³, 1 thread: dense 7.0× (65 → 9.3 ms), CSR 3.1× at 1% and 4.8× at 10% |
| H2 | SIMD and 2 threads each help, combined best, not perfectly multiplicative (shared RAM) | **Matched for dense, not for CSR.** Dense 6.4× and 1.9× would multiply to 12.4×, measured 11.1×. CSR 2.0× and 2.0× gave 3.97× (almost perfectly multiplicative) |
| H3 | Dense wins at high density; SIMD and threads move the break-even lower | **Partly.** Dense only wins above about 43–50%, much higher than expected. SIMD lowered the break-even (scalar > 50% → SIMD 43% at 1024³), but 2 threads raised it again (≈ 50%), because CSR scaled better with threads (2.0×) than my dense kernel (1.7×) |
| H4 | Conversion pays off only if the matrix is reused | **Mostly not matched.** Conversion (1.6–6.9 ms at 1024²) is far cheaper than one dense multiply (52 ms), so converting for a single use already pays off up to 30% density; only at 50% are 4 uses needed |
| H5 | Narrow B makes CSR less advantageous (overheads dominate) | **Matched only when conversion is counted.** Without conversion CSR beat dense at every density for N = 64; with conversion (6.6–28 ms for a 2048² matrix vs a 12.6 ms dense multiply) the break-even falls to 8.8% |
| H6 | Throughput drops past each cache level; CSR more sensitive | **Matched for CSR, not for dense.** Dense stays at about 28 GFLOP/s (1T) from 48 KiB to 27 MiB thanks to blocking; CSR peaks when B ≈ 1–2 MiB and loses about 40% once B (4–17 MiB) reaches or exceeds the L3 |
| H7 | Banded fastest; power-law breaks with equal-row split, nnz split fixes it | **Matched.** Banded 8.6 vs 7.6 GFLOP/s (uniform); power-law 2-thread speedup 1.11× with row split vs 1.83× with nnz split |
| H8 | A sweet-spot tile size exists | **Matched.** Dense block 64–128 best (2.2× faster than no blocking, 32 too small); CSR tile 32 best, tile 8 at 10% density is slower than no tiling |
| H9 | Column-major B hurts naive dense, row-major better for CSR; spread SMT better than compact; auto-vectorization speeds up scalar kernels | **Layout: opposite for naive dense, matched for CSR.** Column-major B made naive dense 2.9× faster and CSR 4.8× slower. **SMT: matched.** **Auto-vec: matched** (scalar 2.4–2.7× faster), plus a surprise: it made my hand-written SIMD kernel 1.5× slower |

## 3. Results

### 3.1 Correctness and baselines (Fig. 1, tables §1)
All 29,370 self-test checks and all 283 benchmark results matched the reference (max relative error 1.9e-7, i.e.
float rounding). Single thread at 512³:

| Kernel | 1% density | 10% density |
|---|---|---|
| dense naive (i-j-k) | 364 ms | 359 ms |
| dense scalar (i-k-j) | 64.8 ms (4.1 GFLOP/s) | 67.1 ms |
| dense SIMD, no blocking | 24.2 ms | 23.9 ms |
| dense SIMD, blocked | 9.3 ms (28.9 GFLOP/s) | 9.1 ms |
| CSR scalar | 0.71 ms | 6.96 ms |
| CSR SIMD (best tile) | 0.23 ms | 1.44 ms |

Dense time does not change with density, as expected: zeros are multiplied like any other number. CSR time grows
about 10× from 1% to 10%, proportional to nnz. Loop order alone matters 5.6×: naive i-j-k walks down a column of B
(2 KiB stride, a new cache line for every element), while i-k-j walks along rows.

### 3.2 SIMD and threading (Fig. 2, tables §2; 1024³)

| | SIMD only | 2 threads only | SIMD + 2 threads |
|---|---|---|---|
| dense (vs 549 ms scalar 1T) | 6.4× | 1.9× | 11.1× |
| CSR 1% (vs 6.2 ms) | 2.0× | 2.0× | 4.0× |
| CSR 10% (vs 58.7 ms) | 2.4× | 2.0× | 4.6× |

SIMD helps dense far more than CSR. In the blocked dense kernel each B value loaded into a register is used for 4
rows of A, and each A value for 16 columns, so the core does many FMAs per load. In CSR each B value is used for one
FMA, and the column index has to be read first, so the kernel is limited by loads, not by math. Threads give
about 2× for both because each core has its own L1/L2. For dense SIMD the combination falls short of
multiplicative (11.1× instead of 12.4×; 2 threads only 1.7× faster than 1). My explanation is that with both
cores busy the boost clock is lower and both cores share the L3 and memory; I did not measure the clock to confirm this.

### 3.3 Density break-even (Fig. 3, tables §3)

| Size | Comparison | Break-even density | Including one conversion |
|---|---|---|---|
| 512³ | CSR scalar vs dense scalar (1T) | > 50% (CSR always faster) | > 50% |
| 512³ | CSR SIMD vs dense SIMD (1T) | > 50% | 48% |
| 512³ | CSR SIMD vs dense SIMD (2T) | > 50% | 43% |
| 1024³ | CSR scalar vs dense scalar (1T) | > 50% | > 50% |
| 1024³ | CSR SIMD vs dense SIMD (1T) | 43% | 40% |
| 1024³ | CSR SIMD vs dense SIMD (2T) | ≈ 50% (49.9 vs 51.6 ms, within noise) | 46% |

On my laptop CSR stays faster until roughly half the matrix is nonzero. That is much higher than I expected, for two
reasons visible in the data:
1. My dense kernel reaches only 40–55% of the machine peak (Section 3.7). If dense ran at the measured 2-thread peak
   (104.5 GFLOP/s, 20.5 ms for 1024³), the break-even would drop to about 21% (CSR 2T takes 18.1 ms at 20% and 29.1 ms at 30%).
2. CSR with the register tile reaches 20–26 GFLOP/s at high density because B (4 MiB at 1024²) largely stays in
   the L2/L3, so the "irregular" B accesses cost less than the worst case.

So the break-even point depends on how good each implementation is, not only on the density. SIMD lowered it for the
1-thread case (scalar never crosses, SIMD crosses at 43%), but going to 2 threads raised it again, because CSR scaled
2.0× while my dense kernel scaled 1.7×.

One noisy point: CSR SIMD 1T at 512³ and 20% density had a 91% spread between repetitions (a background spike),
which causes the bump in Fig. 3 (left).

### 3.4 Conversion cost (tables §3)
Converting the 1024 × 1024 dense matrix to CSR takes 1.6 ms (0.1%) to 6.9 ms (50%): one pass to count, one to copy,
about n² work against n³ for the multiply. That is 3% to 13% of one dense SIMD multiply (51.6 ms), so converting
for a single multiplication already pays off up to 30% density; at 50% it takes 4 multiplications to recover the cost.
Conversion only becomes important when the multiply itself is cheap (next section).

### 3.5 Rectangular shapes (Fig. 4, tables §4)
- **A 2048×2048 times B 2048×64 (narrow B):** the dense multiply takes only 12.6 ms (N is small), but converting
  the 2048 × 2048 matrix to CSR takes 6.6–28 ms. Counting the multiply alone, CSR is faster at every density;
  counting a one-time conversion, CSR only wins below 8.8% density. With a narrow B the conversion is the dominant cost.
- **A 256×4096 times B 4096×1024:** break-even 26.5% (23.6% with conversion), lower than the square case. Each
  nonzero pulls a row from a 16 MiB B that does not fit in the L3.

### 3.6 Working-set transitions (Fig. 5, tables §5)
- **Dense SIMD** stays flat at 25–28 GFLOP/s (1 thread) and 40–47 (2 threads) from n = 64 (48 KiB) to n = 1536 (27 MiB).
  The cache blocking (128 × 128 B panel = 64 KiB, fits in L2) keeps the data the inner loops touch small whatever n is.
  The only dip is at n = 1024 (25.0 vs ~28). My guess is cache-set conflicts: rows exactly 4 KiB apart map to the
  same cache sets, a known problem with power-of-two sizes. I did not test other sizes near 1024 to confirm.
- **CSR SIMD** (A 4096², 0.5%, B grows with N): 1 thread rises from 5.0 to 8.0 GFLOP/s as N grows to 128 (longer
  vectors per nonzero), peaks at B = 1–2 MiB, then falls to 4.9–5.7 GFLOP/s once B is 4–17 MiB (at or beyond the
  4 MiB L3), about 40% lower. CSR is the cache-sensitive kernel because the order it reads B rows is set by the random
  column indices, so blocking cannot help it.

### 3.7 Roofline (Fig. 6, tables §0 and §6)
Measured ceilings: FMA peak 104.5 GFLOP/s with 2 threads (matches 2 × 3.3 GHz × 16 FLOP/cycle for Zen's two
128-bit FMA pipes), read bandwidth 28.6 GB/s (2 threads), ridge point 3.6 FLOP/byte. The 1-thread peak measured
45.4, below the 52.8 expected per core; possibly the clock had not fully boosted in that first run.

- **Dense SIMD:** arithmetic intensity 171 FLOP/byte (far right of the ridge, compute-bound); achieved 24.9 GFLOP/s
  with 1 thread (55% of the measured 1-thread peak) and 41.6 with 2 threads (40% of the 2-thread roof). The gap is the missing tuning (no packing of A/B into contiguous panels, a small 4×16 micro-kernel).
- **Dense scalar:** 3.9 GFLOP/s, well below the scalar ceiling of 13 GFLOP/s (peak/8).
- **CSR SIMD:** best-case AI from 0.3 (0.1% density) to 85 FLOP/byte (50%), worst-case AI about 0.5. Achieved
  3.7–26 GFLOP/s. At low density it sits under the bandwidth slope (memory-bound, about 42% of the roof). At high density it
  levels off at 20–26 GFLOP/s, which is above the worst-case bandwidth bound (0.5 × 28.6 = 14 GFLOP/s), so B rows
  are being reused from cache, but far below the compute roof, because each FMA needs its own B load.

### 3.8 Structure and load balance (Fig. 7, tables §7; 1024², 1%)

| Structure | 1T GFLOP/s | 2T speedup, split by nnz | 2T speedup, split by rows |
|---|---|---|---|
| uniform | 7.6 | 1.83× | 1.84× |
| banded | 8.6 | 1.78× | 1.78× |
| power-law | 7.4 | 1.83× | **1.11×** |

With the same number of nonzeros, banded is 12% faster on one thread: neighbouring rows need the same rows of B,
which are still in cache. For the power-law matrix, splitting rows equally gives thread 0 the first 512 rows, which
hold most of the nonzeros, so thread 1 finishes early and waits. Splitting by nonzeros fixes it.

### 3.9 Tiling (Fig. 8, tables §8)
- **Dense block size** (1024³, 1T): none 11.1 GFLOP/s, 32 → 15.3, 64 → 22.2, 128 → 24.5, 256 → 24.0, 512 → 24.1.
  Without blocking, the B rows a C tile needs over the full K = 1024 don't stay in L1; blocks of 32 load and store
  C too often. 64–128 keep the B panel in L1/L2.
- **CSR tile width** (1T): 32 columns is best (13.5 GFLOP/s at 1%, 12.7 at 10%). Narrow tiles re-read the row's
  column indices and values once per tile: at 10% density, tile 8 (5.1 GFLOP/s) is slower than no tiling (8.8).
  Tile 64 (8 accumulators) is slightly slower than 32.

## 4. AI-resilience checkpoint: "optimizations" that lose (Fig. 9, tables §9)

1. **Hand-written SIMD + compiler auto-vectorization = slower.** Turning on auto-vectorization (plain `-O3`) made
   the scalar kernels 2.4–2.7× faster (dense scalar 558 → 204 ms), so a "scalar baseline" built with default flags is
   not scalar, and it would cut my reported dense SIMD speedup from 6.2× to 2.3×. The surprise: the same flag made my
   blocked intrinsics kernel *slower* (90.5 → 135 ms). My guess is that the compiler re-vectorized the loops around
   the intrinsics (the C-row zeroing and the scalar edge loops) and that changed register use or alignment; I did not
   inspect the assembly. Lesson: the compiler flags are part of the experiment.
2. **Changing the layout of B helps one kernel and ruins another.** Storing B column-major made naive dense 2.9×
   faster (the dot product now reads B contiguously), but made CSR 4.8× slower (7.8 → 37 ms), because CSR needs whole
   rows of B and now has to gather one float per cache line.
3. **SMT does not add compute.** Two threads on the two SMT siblings of one core ("compact") made dense SIMD
   slower than one thread (0.92×): they share one FMA unit and L1/L2. Four threads (1.47×) were worse than two
   threads on separate cores (1.72×). CSR got a little from SMT (compact 1.23×; 4 threads 1.87× vs 1.78× at 1%), since
   a second thread can overlap memory stalls, but at 10% density 4 threads were slower than 2 again.
4. **Row partitioning on a skewed matrix** (Section 3.8): the 2-thread version is only 1.11× faster.
5. **Register tiling at the wrong width** (Section 3.9): a tile of 8 at 10% density is 1.75× slower than no tile.

## 5. Practical recommendations (for this laptop)
- For a matrix that is mostly zeros, use CSR: up to about 40–50% density against my dense kernel, and up to roughly
  20% against a dense kernel running at machine peak. Below 5% density it is not close: CSR is 10–100× faster.
- Converting to CSR pays off even for a single use unless the density is very high or B is narrow (N = 64: only below about 9%).
- Use 2 threads (one per physical core) for dense; for CSR, 4 threads give at most a few percent.
- For CSR, split work by nonzeros, keep B row-major, and use a 16–32-column register tile.
- Use cache blocking of 64–128 for dense GEMM; it removes the cache-size dependence.
- Build the scalar baseline with `-fno-tree-vectorize`, or the SIMD speedup is misreported.

## 6. Limitations
- One laptop, Windows only, no hardware counters (no perf); cache explanations come from working-set sweeps.
- Quick profile with 3 repetitions; boost clock and temperature were not controlled or recorded (power plan allows 5–100%).
- Chrome was open during the runs, and the fan ran loud (the laptop was hot), so background load and thermal throttling add noise; this probably explains the few points with a large spread between repetitions (15 of 283 above 20%).
- My dense GEMM is not a tuned BLAS (about 40% of peak); the break-even density against a vendor BLAS would be lower (about 20% estimated above).
- Only CSR (no CSC) and float32; random matrices, not real-world sparse matrices.
- The optional GPU/CUDA extension was not done (no NVIDIA GPU).
