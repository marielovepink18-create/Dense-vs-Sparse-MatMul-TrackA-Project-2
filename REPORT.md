# Dense vs. Sparse Matrix Multiplication: Report

**Course:** ECSE 4320/6320 Advanced Computer Systems, Track A Project 2  **Author:** `Marie Morales`  **Date:** `<<date>>`

> Skeleton. Numbers go in after the runs, from `data/processed/tables.md` and `plots/`. Lines in `<<...>>` are placeholders.


## 0. AI-use note

**Tools:** Claude (Anthropic), in a chat/coding session.

**What it generated:** the benchmark program (`src/spmm_bench.cpp`: dense and CSR kernels, thread pool, matrix
generators, self-test, peak/bandwidth tests), the build script, the experiment runner, the parser and plotting scripts,
the PowerShell environment script, the repository layout, and the skeleton of this report.

**What I did myself:**
- I wrote my own predictions in `HYPOTHESES.md` and committed them before running any experiment.
- I built the program on my laptop with the CLion MinGW compiler, ran the self-test, and ran every experiment myself.
- `<<hand checks you did from docs/STUDENT_CHECKLIST.md, e.g. recomputed GFLOP/s for one row, watched Task Manager, broke the code on purpose and saw --test fail>>`
- `<<anything that broke and how you fixed it>>`
- I read each results section, checked the numbers against my tables, and corrected the wording where it did not match what I understood or what the data showed.

**Bugs/pitfalls found while the code was being developed (verified, not just claimed):**
- The first version of the FMA peak test reported a peak about 1.5× too high on the development machine: all
  12 accumulator chains started from the same value, so the compiler proved they were identical, computed one chain
  and added it up 12 times (visible in the disassembly). Fixed by giving each chain a different start value read
  through a `volatile`. Peak numbers are only trustworthy after checking the generated code or a hand calculation.
- With GCC 12+ even `-O2` auto-vectorizes simple loops, so a "scalar" baseline can secretly be SIMD and make the
  SIMD speedup look smaller. The main build uses `-fno-tree-vectorize`; the `autovec` stage shows the difference (Section 3.9).


## 1. Methodology

| Item | Value |
|---|---|
| Machine | `<<model, CPU, cores/threads, max clock, RAM>>` |
| Caches | `<<L1d / L2 per core, L3 shared>>` (from `data/env/environment.txt`) |
| OS | `<<Windows 11 build>>` |
| Compiler / flags | `<<MinGW g++ version>>`; `-O3 -fno-tree-vectorize -mavx2 -mfma -Wa,-muse-unaligned-vector-move` + link variant `<<from data/env/build.txt>>`; auto-vec binary `-O3` |
| Data type | 32-bit float, row-major A, B, C (B column-major only in the layout test) |
| SMT / pinning | `<<2 cores / 4 threads>>`; threads pinned with `SetThreadAffinityMask`, one per physical core first ("spread"); core map from `--info` |
| Frequency policy | Windows power plan `<<name>>` (no Linux-style governor); laptop plugged in |
| Repetitions | 1 warm-up, then 3 repetitions (quick profile), each at least 0.05 s of back-to-back calls; median reported |
| Correctness | `--test` (29,370 checks, double-precision reference with rounding bound, CSR invariants, round trip) `<<PASSED>>`; every benchmark row compared with a reference (`ok` column) |
| Peak / bandwidth | measured by `--peak` (12 FMA chains/thread) and `--stream` (64 MB arrays) |

FLOP counts: dense 2·M·N·K; CSR 2·nnz·N ("useful" FLOPs). "Dense-equivalent GFLOP/s" = 2·M·N·K / time, which
lets dense and sparse be compared on one scale. Bytes for arithmetic intensity: dense 4(MK + KN + MN);
CSR best case 8·nnz + 4(M+1) + 4·(rows of B needed)·N + 4·M·N, worst case replaces the B term with 4·nnz·N.

## 2. Hypotheses and outcome

| H | My prediction (from HYPOTHESES.md) | Outcome |
|---|---|---|
| H1 | | |
| H2 | | |
| H3 | | |
| H4 | | |
| H5 | | |
| H6 | | |
| H7 | | |
| H8 | | |
| H9 | | |

## 3. Results

### 3.1 Correctness and baselines (Fig. 1)
<<self-test result; max relative error; scalar vs SIMD single-thread numbers for dense and CSR.>>

### 3.2 SIMD and threading (Fig. 2)
<<SIMD-only, threads-only, combined speedups. Expect SIMD to help dense far more than CSR: dense reuses each loaded
B value across 4 rows in registers, CSR does one FMA per loaded B value, so it is limited by loads/memory.>>

### 3.3 Density break-even (Fig. 3)
<<crossover densities per size and configuration, with and without conversion. Explain why the crossover moves:
a better dense kernel (SIMD, blocking) lowers the break-even density; threads help both about equally.>>

### 3.4 Conversion cost
<<conversion time vs one multiply; uses needed to amortize.>>

### 3.5 Rectangular shapes (Fig. 4)

### 3.6 Working-set transitions (Fig. 5)
<<where GFLOP/s drops relative to L1/L2/L3; dense is protected by blocking, CSR's B accesses are irregular.>>

### 3.7 Roofline (Fig. 6)
<<peak, bandwidth, ridge point; where each kernel sits; % of roof.>>

### 3.8 Structure and load balance (Fig. 7)
<<banded vs uniform vs power-law; rows vs nnz partitioning.>>

### 3.9 Tiling (Fig. 8)

## 4. AI-resilience checkpoint: an "optimized" version that loses (Fig. 9)
<<pick the clearest from your data: column-major B for CSR; row-partitioning on power-law; SMT 4 threads vs 2 for
dense; tile=64 losing at high density / small N; converting to CSR for a single use at mid density.
Explain why it looked like it should help and what the data showed.>>

## 5. Practical recommendations
<<when to use dense vs CSR on this machine; what density; when conversion pays off; how many threads.>>

## 6. Limitations
- One laptop, Windows only, no hardware counters (Windows has no perf; cache behaviour is inferred from working-set sweeps).
- `quick` profile: 3 repetitions; laptop frequency boost and temperature are not controlled.
- My dense GEMM is not a tuned BLAS (no packing), so the break-even density against a vendor BLAS would be lower.
- Optional GPU/CUDA extension not done (no NVIDIA GPU).
