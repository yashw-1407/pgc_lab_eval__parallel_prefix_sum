# PGC Lab Evaluation Checkpoints — Parallel Prefix Sum (Theme 2)

This document summarizes the five evaluation checkpoints for **Theme 2: Parallel Prefix Sum (Scan)**, aligned with the implementation in `main.cu` and the latest measured execution on the **NVIDIA GeForce RTX 4050 Laptop GPU** (`results/new_run/`).

---

## CP1 — Scan Concept

### Inclusive vs. Exclusive Prefix Sum

Given an input array $A = [a_0, a_1, \dots, a_{n-1}]$ and an associative binary operator (addition):
- **Inclusive scan:** $y_i = \sum_{j=0}^{i} a_j$ (each element includes $a_i$).
- **Exclusive scan:** $y_0 = 0$, $y_i = \sum_{j=0}^{i-1} a_j$ for $i \ge 1$ (each element excludes $a_i$).

### Eight-Element Worked Example

Verified output from `main.cu` (`results/new_run/execution_log.txt`):

```text
Input:     3 1 7 0 4 1 6 3
Inclusive: 3 4 11 11 15 16 22 25
Exclusive: 0 3 4 11 11 15 16 22
```

### Applications of Prefix Sum

1. **Stream Compaction:** Given a predicate array of `0`s and `1`s, an exclusive scan computes the exact compacted output index for every kept element in parallel.
2. **Parallel Radix Sort:** Computes per-bucket prefix offsets for scattering keys into sorted positions without write conflicts.

---

## CP2 — Simple Scan (Hillis-Steele)

### Shared-Memory Implementation

`hillisScan<B>` uses two shared-memory ping-pong buffers (`__shared__ int s0[B]`, `s1[B]`) to avoid read-after-write hazards across threads in a block:
- Load `s0[tid] = (idx < n) ? input[idx] : 0`.
- For `offset = 1, 2, 4, ..., B/2`:
  - Each thread reads `src[tid]` and (if `tid >= offset`) adds `src[tid - offset]`, writes to `dst[tid]`, calls `__syncthreads()`, and swaps `src` and `dst`.
- Outputs inclusive (`src[tid]`), exclusive (`tid == 0 ? 0 : src[tid - 1]`), and block sum (`src[B - 1]`).

### Step-by-Step Diagram ($N = 8$, `Input = [3, 1, 7, 0, 4, 1, 6, 3]`)

```text
Initial:   [ 3,  1,  7,  0,  4,  1,  6,  3 ]
Offset 1:  [ 3,  4,  8,  7,  4,  5,  7,  9 ]
Offset 2:  [ 3,  4, 11, 11, 12, 12, 11, 14 ]
Offset 4:  [ 3,  4, 11, 11, 15, 16, 22, 25 ]  (Inclusive)
Shift R:   [ 0,  3,  4, 11, 11, 15, 16, 22 ]  (Exclusive)
```

### Complexity

- **Parallel depth (steps):** $O(\log B)$ per block ($\log_2 8 = 3$ steps).
- **Total work:** At each of the $\log_2 B$ steps, $B - \text{offset}$ additions are performed, giving $O(B \log B)$ work per block (or $O(n \log n)$ for a single-block scan of $n$ elements; $O(N \log B)$ across $N$ elements with fixed block size $B$).

---

## CP3 — Work-Efficient Scan (Blelloch)

### Algorithm Phases (`blellochScan<B>`)

Uses a single shared-memory array `temp[B]` in two tree-based passes:

1. **Up-Sweep (Reduce):** For `offset = 1, 2, ..., B/2`, active threads at `index = (tid + 1) * 2 * offset - 1` compute `temp[index] += temp[index - offset]`.
2. **Root Reset:** Thread `0` saves the block total `temp[B - 1]` to `blockSums[blockIdx.x]` and sets `temp[B - 1] = 0`.
3. **Down-Sweep:** For `offset = B/2` down to `1`, active threads swap `temp[index - offset]` with `temp[index]` and add the old left child into `temp[index]`.
4. **Output:** `exclusive[idx] = temp[tid]` and `inclusive[idx] = temp[tid] + value` (using the original input `value` saved in a register).

### Complexity

- **Total work:** Up-sweep performs $B - 1$ additions; down-sweep performs $B - 1$ additions and swaps. Total work is **$O(B)$** per block ($O(n)$ for a single block, $O(N)$ hierarchically for fixed $B$).
- **Parallel depth:** $2 \log_2 B = O(\log B)$ steps (twice the barrier count of Hillis-Steele).

---

## CP4 — Large Arrays and Results

### Hierarchical Multi-Block Scanning

`runGPU<B, HILLIS>` builds a chain of `ScanLevel` structures until `blocks == 1`:
1. **Bottom-up local scans:** Runs `hillisScan` or `blellochScan` on level `0` (input) and then on each level's `sums` array.
2. **Top-down offset propagation:** Runs `addOffsets` from level `L - 2` down to `0`, adding `upper.exclusive[blockIdx.x]` to both `inclusive[idx]` and `exclusive[idx]`.

### Measured Environment & Correctness (`results/new_run/`)

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (Compute Capability 8.9, Driver 595.97, CUDA 13.5)
- **Correctness:** 8-element demo PASSED; 9/9 edge-case tests (`N = 0, 1, 7, 255, 256, 257, 513, 4097, 65537`) PASSED; **36/36** benchmark configurations PASSED.
- **Timing methodology:** 1 warm-up run followed by 10 timed repetitions. GPU timing uses CUDA events around `execute()` (all scan and offset kernels), excluding `cudaMalloc`, `cudaMemcpy`, and `cudaFree`.

### CPU vs. GPU Timing Summary (`Block Size = 256`)

| Array Size ($N$) | CPU Time (ms) | Hillis-Steele (ms) | Blelloch (ms) | Best Speedup (B=256) |
| ---: | ---: | ---: | ---: | :--- |
| 256 | 0.00016 | 0.0071744 | 0.0054272 | 0.0295x (Blelloch) |
| 512 | 0.00028 | 0.0198656 | 0.0204800 | 0.0141x (Hillis-Steele) |
| 1,024 | 0.00051 | 0.0192320 | 0.0221184 | 0.0265x (Hillis-Steele) |
| 65,536 | 0.02908 | 0.0220160 | 0.0264512 | 1.3209x (Hillis-Steele) |
| 262,144 | 0.13129 | 0.0391104 | 0.0429056 | 3.3569x (Hillis-Steele) |
| 1,048,576 | 0.71570 | 0.0845728 | 0.1257470 | 8.4625x (Hillis-Steele) |

Across all block sizes, maximum kernel speedup reached **8.67x** (Hillis-Steele, $N = 1{,}048{,}576$, $B = 512$) and **5.69x** (Blelloch, $N = 1{,}048{,}576$, $B = 256$).

---

## CP5 — Analysis

### Work Efficiency vs. Step Efficiency

- Blelloch is asymptotically work-efficient ($O(N)$ vs. Hillis-Steele's $O(N \log B)$), yet **Hillis-Steele was faster at every large input size** (`0.0825 ms` vs `0.1257 ms` best at $N = 1{,}048{,}576$).
- Hillis-Steele uses half as many `__syncthreads()` barriers ($\log_2 B$ vs. $2 \log_2 B$) and keeps all threads in each warp executing uniformly.

### Shared-Memory Bank Conflicts

- Blelloch's strided access pattern (`(tid + 1) * 2 * offset - 1`) steps by powers of two, which theoretically introduces shared-memory bank conflicts as `offset` grows (mitigable via conflict-free padding).
- Bank conflicts are a **theoretical explanation** here, as hardware counters were not profiled with Nsight Compute.

### Effect of Block Size

- At $N = 1{,}048{,}576$, `B = 512` (`0.0825 ms`) and `B = 256` (`0.0846 ms`) outperform `B = 1024` (`0.1110 ms`) for Hillis-Steele; for Blelloch, `B = 256` (`0.1257 ms`) is best and `B = 1024` (`0.1814 ms`) is slowest.
- Larger blocks require more barrier steps ($\log_2 B = 10$ vs. $8$) and can lower SM occupancy. For small arrays ($N \le 1024$), `B = 1024` is fastest because it avoids multi-level kernel launches.

### Industry Applications

- **Stream compaction**, **parallel radix sort**, and **parallel output position allocation** in GPU graph algorithms and query engines.
