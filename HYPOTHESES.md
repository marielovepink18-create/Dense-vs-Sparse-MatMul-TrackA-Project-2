# Pre-experiment hypotheses


Machine: `<<laptop model, CPU (cores/threads), RAM>>`

Useful facts for predicting (check them in `data/env/environment.txt` after `capture_env.ps1`):
- Dense GEMM does 2·M·N·K floating-point operations no matter how many zeros A has.
- CSR SpMM does 2·nnz·N operations, but reads B one row at a time in an order set by the column indices of A.
- AVX2 processes 8 floats per instruction. The CPU has a small L1 and L2 per core and a shared L3.

## H1. Single-thread baselines (scalar vs SIMD)
I expect SIMD to make dense multiplication significantly faster because it can process 8 floats per instruction. 
CSR may see a smaller improvement because its irregular memory accesses limit how efficiently it can use SIMD.


## H2. SIMD vs threading vs both
I expect SIMD and 2 threads to each improve performance, with the combination providing the greatest speedup.
However, I don't expect the improvements to multiply perfectly because both cores share RAM bandwidth.

## H3. Density break-even
I expect dense multiplication to become faster at higher densities because CSR has extra overhead from indexing 
and irregular memory access. SIMD and additional threads should make dense multiplication faster, 
causing the break-even point to occur at a lower density.

## H4. Conversion cost
I expect converting a dense matrix to CSR to be worthwhile when the same matrix is multiplied 
many times because the initial conversion cost can be spread across multiple operations. 
If the matrix is only multiplied once, conversion may take longer than the time saved.

## H5. Rectangular shapes
I expect a narrow B to make CSR less advantageous because there is less multiplication work per nonzero, 
making indexing and conversion overhead more significant. A wider B should make CSR more efficient 
because each nonzero contributes to more calculations.

## H6. Working-set / cache transitions
I expect throughput to decrease as the working set grows beyond L1, L2, and L3 cache capacities. 
CSR should be more sensitive because its irregular memory accesses make it harder to reuse data once B no longer fits in cache.

## H7. Sparsity structure and load balance
I expect the banded structure to be fastest on one thread because neighboring rows reuse nearby data from B. 
Splitting power-law data by equal row counts will cause poor load balancing because a few rows contain most of the work, 
while splitting by nonzero count should perform better.

## H8. Tiling
I expect there to be an ideal tile size that provides good cache reuse without using too much memory. 
Tiles that are too small add loop overhead, while tiles that are too large may exceed cache capacity and reduce performance.

## H9. Things that look like optimizations
I expect column-major storage to hurt naive dense multiplication because it accesses data less efficiently, 
but it may help CSR depending on its access pattern. However, CSR benefits from reading entire rows of B, 
so row-major storage should generally be better. I expect 2 threads on separate cores to provide better performance 
than 2 threads sharing one core because SMT threads compete for execution units and cache. Using all 4 logical CPUs 
may provide a smaller improvement because threads on the same core share resources. I expect automatic vectorization to 
make the scalar kernels faster, reducing the performance difference between scalar and manually optimized SIMD kernels.

