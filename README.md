# Dense vs. Sparse Matrix Multiplication (ECSE 4320/6320, Track A Project 2)

Dense GEMM vs. CSR sparse-times-dense (SpMM) on one Windows laptop: scalar, AVX2 SIMD, multithreaded and
SIMD+multithreaded kernels; density break-even, conversion cost, working-set (cache) transitions, roofline,
sparsity structure and load balance, tiling, and cases where an "optimization" does not help.

Everything is scripted: `src/spmm_bench.cpp` is the benchmark (all kernels are my own; no BLAS),
`scripts/run_experiments.py` runs the experiment matrix and stores raw CSV in `data/raw/`;
`parse_results.py` and `analyze_plots.py` produce `data/processed/` and `plots/`.

## What I actually ran (my results)

- **Machine:** HP Laptop 17z-cp000, AMD Athlon Gold 3150U (2 cores / 4 threads, up to 3.3 GHz), 10 GB RAM,
  Windows 11 Home build 22631, on AC power, "HP Recommended" power plan. Details in `data/env/`.
- **Compiler:** CLion 2026.2.3 bundled MinGW g++ 15.2.0. The fully static link failed with this compiler, so
  `build.ps1` used its second variant (`-static-libgcc -static-libstdc++`, `libwinpthread-1.dll` copied into `build\`);
  exact flags in `data/env/build.txt`.
- **Self-test:** 29,370 checks, PASSED (`data/raw/selftest.txt`). All 283 measured configurations matched the reference.
- **Profile:** `quick` (3 repetitions per point, median reported); all 12 stages, about 1.5 minutes of measurement.
- **Commands (PowerShell, in the repo folder):**
  ```powershell
  pip install -r requirements.txt
  powershell -ExecutionPolicy Bypass -File scripts\build.ps1
  powershell -ExecutionPolicy Bypass -File scripts\capture_env.ps1
  build\spmm_bench.exe --test
  python scripts\run_experiments.py --profile quick
  python -X utf8 scripts\parse_results.py
  python -X utf8 scripts\analyze_plots.py
  ```
- **Headline results:** CSR beats my dense GEMM up to about 43-50% density (about 21% against a dense kernel at the
  measured machine peak); converting to CSR pays off after one use up to 30% density; SIMD speeds up dense 6.4× but
  CSR only 2.0-2.4×; SMT siblings add nothing for dense. See `REPORT.md`.

## One-time setup (Windows)

1. **Python 3.10+** with `pip install -r requirements.txt` (same as Project 3).
2. **g++ (MinGW).** The one bundled with CLion works; `scripts\build.ps1` finds it automatically
   (it looks on PATH, then under `C:\Program Files\JetBrains\...\bin\mingw\bin`). If it can't, pass the path:
   `powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -Gxx "C:\...\bin\mingw\bin\g++.exe"`.
3. Plug in the laptop, close browsers/OneDrive/games, and don't use the PC during the runs.
4. Capture the environment: `powershell -ExecutionPolicy Bypass -File scripts\capture_env.ps1`, then fill in
   `data/env/notes.md` by hand.

Disk use is tiny: the binaries are about 2 MB, all data is a few MB of CSV and PNG. The largest run needs about
250 MB of RAM.

## How the benchmark works

| Kernel | What it is |
|---|---|
| `dense_naive` | i-j-k dot products; walks B down a column (stride N). Baseline for the layout pitfall. |
| `dense_scalar` | i-k-j order (unit stride on B and C), scalar. |
| `dense_simd_ikj` | same loop, AVX2 8-wide FMA, no cache blocking. |
| `dense_simd` | cache-blocked (KC = NC = `--dtile`, default 128) with a 4×16 register micro-kernel. |
| `csr_scalar` | for each nonzero A[i,k]: C[i,:] += A[i,k]·B[k,:]. With `--blayout col`, B is column-major. |
| `csr_simd` | AVX2; a column tile of C (`--tile` 8/16/32/64 floats) stays in registers over all nonzeros of the row; `--tile 0` = whole C row in memory. |

- **Threads:** a persistent thread pool (threads are not created inside the timed region), each thread pinned to one
  logical CPU with `SetThreadAffinityMask`. `--pin spread` (default) puts threads on different physical cores first;
  `--pin compact` fills both SMT siblings of a core first. The core map comes from `GetLogicalProcessorInformation`
  and is printed by `--info`.
- **CSR partitioning:** rows are split between threads by equal number of nonzeros (`--part nnz`, default) or
  equal number of rows (`--part rows`).
- **Scalar really is scalar:** the main build uses `-O3 -fno-tree-vectorize`, so the compiler does not secretly
  vectorize the scalar kernels; SIMD kernels use explicit AVX2/FMA intrinsics. A second binary with auto-vectorization
  on (`spmm_bench_autovec.exe`) is only used by the `autovec` pitfall stage.
- **Timing:** one warm-up call, then each repetition repeats the kernel until at least `--min-time` seconds have
  passed and reports time per call; the median of the repetitions is used (min/max also stored).
- **Correctness:** `--test` checks every kernel, thread count, tile size, layout and partitioning on 22 shapes
  (including 1×1×1 and sizes that are not multiples of 8), 5 densities including 0% and 100%, and 3 structures,
  against a double-precision reference with a rounding-error bound; it also checks the CSR invariants and the
  dense→CSR round trip. In addition, every benchmark row is compared with a reference result (`rel_err`, `ok` columns).
- **Peak and bandwidth:** `--peak` runs 12 independent FMA chains per thread; `--stream` measures read-only and
  triad bandwidth on 64 MB arrays (much larger than the L3). These give the roofline.
- **Matrices:** values uniform in [-1, 1]; sparsity `uniform` (each element nonzero with probability d), `banded`
  (nonzeros in a diagonal band), `powerlaw` (row i has nnz ∝ 1/(i+1)). Fixed seed, so every run uses the same matrices.

## Experiment stages (`--stages`)

| Stage | What it measures |
|---|---|
| `env` | FMA peak and memory bandwidth for 1, physical-core and logical-CPU thread counts |
| `selftest` | `--test`; the runner stops if it fails |
| `baseline` | 512³, all kernels, 1 thread, 1% and 10% density |
| `simd_threads` | 1024³: scalar/SIMD × 1..P threads (separates SIMD-only, threads-only, combined) |
| `density` | 512³ and 1024³ (2048³ in `standard`), density 0.1% to 50%, CSR vs dense, 1 and P threads |
| `rect` | 2048×2048·2048×64 and 256×4096·4096×1024 density sweeps |
| `structure` | uniform vs banded vs power-law at 1%, nnz vs rows partitioning |
| `workingset` | dense n = 64..1536; CSR with B growing from 256 KB to 16 MB |
| `tiling` | dense block size and CSR tile width |
| `layout` | row- vs column-major B |
| `smt` | 2 threads on 2 cores vs 2 threads on one core vs all logical CPUs |
| `autovec` | scalar kernels with and without compiler auto-vectorization |

`--profile standard` adds 2048³ and more densities, 5 repetitions (about 45-60 min). `--dry-run` prints the commands.
The binary can also be run by hand, e.g.:
```powershell
build\spmm_bench.exe --info
build\spmm_bench.exe --size 1024 --density 0.01 --kernels dense_simd,csr_simd --threads 1,2 --tile 0,64 --header
```

## Repository layout

| Path | Content |
|---|---|
| `src/spmm_bench.cpp` | all kernels, thread pool, generators, self-test, peak/bandwidth tests, CSV output |
| `CMakeLists.txt` | lets CLion open and build the project (the experiments use `build.ps1`) |
| `scripts/build.ps1` | finds MinGW g++ and builds both binaries with the documented flags |
| `scripts/run_experiments.py` | experiment matrix and runner → `data/raw/*.csv`, `commands.log`, `run_config.json` |
| `scripts/parse_results.py` | raw CSV → `data/processed/runs.csv`, `summary.csv`, `env.csv` |
| `scripts/analyze_plots.py` | plots, crossover detection, roofline, tables (`data/processed/tables.md`) |
| `scripts/capture_env.ps1` | hardware/OS/compiler description → `data/env/environment.txt` |
| `data/raw/`, `data/processed/`, `plots/` | measurements, parsed data, figures |
| `HYPOTHESES.md` | my pre-experiment predictions |
| `REPORT.md` | the report, including the AI-use note |
| `docs/STUDENT_CHECKLIST.md` | hand-validation steps and questions |
