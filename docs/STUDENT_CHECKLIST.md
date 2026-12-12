# Your checklist for today

The assignment says you must be able to understand, validate and explain everything you submit.
These steps also produce the "independently tested" content for the AI-use note.

## Timeline
1. ~10 min: `pip install -r requirements.txt`, build with `scripts\build.ps1`, run `capture_env.ps1`.
2. Write your predictions in `HYPOTHESES.md` and **git commit it before any measurement**.
3. ~2 min: `build\spmm_bench.exe --test` must say PASSED.
4. ~15-25 min: `python scripts\run_experiments.py --profile quick`. Leave the laptop alone, plugged in.
5. `python -X utf8 scripts\parse_results.py` then `python -X utf8 scripts\analyze_plots.py`.
6. Look at every plot. Fill in the report from `data/processed/tables.md`.
7. Push to GitHub (code, raw + processed data, plots, report). `build/` is git-ignored.

## Validate by hand (pick at least 3, mention them in the report)
- Run one point twice and compare: `build\spmm_bench.exe --size 1024 --density 0.01 --kernels dense_simd,csr_simd --threads 1 --header`.
- Check the GFLOP/s formula: for dense, 2·1024³ / time; for CSR, 2·nnz·N / time. Recompute one row of `runs.csv` with a calculator.
- Open Task Manager > Performance > CPU during the 2-thread runs: are 2 logical processors at 100%?
- Check that dense time does not change with density (it multiplies zeros too): run dense_simd at `--density 0.001` and `--density 0.5`.
- Break the code on purpose (e.g. change `p < p1` to `p < p1 - 1` in `csr_scalar`), rebuild, and watch `--test` fail. Undo it.
- Compare the measured peak in `tables.md` section 0 with cores × GHz × FLOPs/cycle for your CPU (Zen: one 256-bit FMA per cycle per core = 16 FLOP/cycle).

## Questions you should be able to answer
1. Why does dense GEMM's time not depend on density, while CSR's grows roughly linearly with nnz?
2. What is arithmetic intensity? Why is dense GEMM compute-bound and CSR SpMM memory-bound?
3. Why does SIMD help dense much more than CSR?
4. What is the break-even density on your laptop, and why does it move when you add threads?
5. When is converting a dense matrix to CSR worth it?
6. Why is splitting rows evenly a bad idea for a power-law matrix?
7. Why do 4 threads on a 2-core/4-thread CPU barely beat 2 threads for dense GEMM?
8. What did the compiler do to the "scalar" code at `-O3`, and why did the main build use `-fno-tree-vectorize`?
9. What does the roofline tell you about how far each kernel is from the hardware limit?
