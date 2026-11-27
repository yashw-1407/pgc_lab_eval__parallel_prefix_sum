# CUDA Parallel Prefix Sum — Performance and Work Efficiency Analysis

## Overview

This project implements and benchmarks sequential and parallel prefix sum (scan) algorithms in CUDA C++. It compares a sequential CPU reference implementation (`std::partial_sum`) against two shared-memory GPU algorithms—Hillis-Steele and Blelloch—extended to arbitrary input sizes through recursive hierarchical multi-block scanning. The goal is to evaluate both correctness and practical GPU performance relative to theoretical work and step complexity.

## Academic Context

- **Course:** Parallel and GPU Computing (PGC) Lab
- **Topic:** Theme 2 — Parallel Prefix Sum (Scan)
- **Institution:** KLE Technological University

## Objectives

1. Implement inclusive and exclusive prefix sums on CPU and GPU.
2. Compare the step-efficient Hillis-Steele scan ($O(B \log B)$ work per block) against the work-efficient Blelloch scan ($O(B)$ work per block).
3. Support arrays larger than a single CUDA thread block using a hierarchical multi-block scan-and-propagate strategy.
4. Verify functional correctness across a worked eight-element example, edge-case input lengths, and large arrays.
5. Benchmark kernel execution time and speedup across multiple array sizes ($256$ to $1{,}048{,}576$ elements) and block sizes ($256$, $512$, and $1024$ threads).

## Implemented Algorithms

### 1. CPU Reference Scan (`cpuScan`)

Uses `std::partial_sum` to compute the inclusive prefix sum in $O(N)$ sequential work, then derives the exclusive scan by setting `exclusive[0] = 0` and `exclusive[i] = inclusive[i - 1]` for $i \ge 1$.

### 2. Hillis-Steele Scan (`hillisScan<B>`)

A step-efficient shared-memory block scan using double-buffered (`s0`, `s1`) ping-pong arrays of size `B`. Across $\log_2 B$ iterations (`offset = 1, 2, 4, ...`), each active thread adds `src[tid - offset]` to `src[tid]` and writes to `dst[tid]`, followed by `__syncthreads()`. The kernel natively produces the inclusive scan; the exclusive scan is obtained by shifting right by one element (`tid == 0 ? 0 : src[tid - 1]`), and thread `0` records `blockSums[blockIdx.x] = src[B - 1]`.

### 3. Blelloch Scan (`blellochScan<B>`)

A work-efficient shared-memory block scan using a single shared array `temp[B]` in two phases:
- **Up-sweep (Reduce):** Builds partial sums bottom-up in $\log_2 B$ steps (`offset = 1, 2, ...`), halving the number of active threads at each step.
- **Root Reset:** Thread `0` saves the total block sum `temp[B - 1]` to `blockSums[blockIdx.x]` and clears `temp[B - 1] = 0`.
- **Down-sweep:** Traverses back down the tree (`offset = B / 2` down to `1`), swapping and accumulating partial sums to produce the exclusive scan in `temp[tid]`.

The inclusive scan is computed as `temp[tid] + value`, where `value` is the original element loaded into a register.

### 4. Hierarchical Multi-Block Scan (`runGPU<B, HILLIS>`)

To scan arrays where $N > B$, `runGPU` constructs a hierarchy of `ScanLevel` descriptors until a level fits in a single block (`blocks == 1`), then executes:
1. **Bottom-up local scans:** Scans level `0` (input array) and recursively scans `sums` arrays at each higher level.
2. **Top-down offset propagation (`addOffsets`):** Starting from the second-highest level down to level `0`, adds `upper.exclusive[blockIdx.x]` to both `inclusive[idx]` and `exclusive[idx]`.

## Inclusive and Exclusive Scan

Verified eight-element demonstration from `main.cu` and `results/new_run/execution_log.txt`:

```text
Input:     3 1 7 0 4 1 6 3
Inclusive: 3 4 11 11 15 16 22 25
Exclusive: 0 3 4 11 11 15 16 22
```

## Algorithm Comparison

For a single block of $B$ elements, and for hierarchical execution over $N$ elements with fixed block size $B$:

| Algorithm | Single-Block Work | Multi-Block Work (Fixed $B$) | Single-Block Parallel Depth | Shared Memory per Block | Algorithmic Approach | Native Scan Output |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| CPU Reference | $O(B)$ | $O(N)$ | $O(N)$ (sequential) | N/A (host RAM) | Sequential `std::partial_sum` | Inclusive |
| Hillis-Steele | $O(B \log B)$ | $O(N \log B)$ | $O(\log B)$ | $2B$ ints (ping-pong) | All-threads neighbor doubling | Inclusive |
| Blelloch | $O(B)$ | $O(N)$ | $O(\log B)$ | $B$ ints (in-place) | Balanced tree up-sweep / down-sweep | Exclusive |

*Note: Multi-block execution with fixed block size $B$ adds $O(N / B)$ work for scanning block sums and $O(N)$ work for `addOffsets`, preserving $O(N \log B)$ total work for Hillis-Steele and $O(N)$ total work for Blelloch.*

## Multi-Block Execution Flow

```mermaid
flowchart TD
    A["Input Array (N elements)"] --> B["Level 0: Local Block Scan (B threads/block)"]
    B --> C["Extract Block Sums (N/B elements)"]
    C --> D{"More than 1 block?"}
    D -- Yes --> E["Next Level: Scan Block Sums Recursively"]
    E --> D
    D -- No --> F["Top-Level Exclusive Scan Ready"]
    F --> G["Top-Down Offset Propagation (addOffsets)"]
    G --> H["Globally Correct Inclusive & Exclusive Prefix Sums"]
```

## Project Structure

```text
.
├── main.cu
├── run.bat
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   └── checkpoints.md
├── scripts/
│   └── plot_results.py
└── results/
    ├── original_run/
    │   ├── results.csv
    │   ├── plots/
    │   │   ├── block_size.png
    │   │   └── execution_time.png
    │   └── screenshots/
    │       ├── run_1.png
    │       ├── run_2.png
    │       └── run_3.png
    └── new_run/
        ├── cuda_version.txt
        ├── execution_log.txt
        ├── gpu_info.txt
        ├── kernel_times.csv
        ├── results.csv
        ├── plots/
        │   ├── block_size.png
        │   ├── execution_time.png
        │   └── speedup.png
        └── screenshots/
            ├── 1_gpu_and_eight_element.png
            ├── 2_additional_correctness_tests.png
            ├── 3_performance_benchmark_results.png
            └── 4_completion_message.png
```

## System Configuration

Recorded from `results/new_run/gpu_info.txt`, `results/new_run/cuda_version.txt`, and `results/new_run/execution_log.txt`:

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB VRAM)
- **Compute Capability:** 8.9 (Ada Lovelace)
- **NVIDIA Driver:** 595.97 (WDDM, CUDA Driver 13.2)
- **CUDA Toolkit (`nvcc`):** Release 13.5, V13.5.37 (`Build cuda_13.5.r13.5/compiler.39125733_0`)
- **Compiler Flags (`run.bat`):** `nvcc -O2 -std=c++17 -arch=sm_89 main.cu -o scan.exe`

## Build and Execution

Running the CUDA experiment requires Windows, an NVIDIA GPU supporting at least 1024 threads per block, the NVIDIA CUDA Toolkit (`nvcc`), and a compatible C++ host compiler (MSVC via **x64 Native Tools Command Prompt**).

1. Open **x64 Native Tools Command Prompt for VS** and navigate to the repository root.
2. If targeting a GPU with a compute capability other than 8.9, update `-arch=sm_89` in `run.bat`.
3. Compile and run the benchmark:

```bat
run.bat
```

`run.bat` captures `nvidia-smi` and `nvcc --version`, compiles `main.cu` into `scan.exe`, executes `scan.exe`, and saves logs and CSVs into `results/new_run/`.

To regenerate the performance plots from existing CSV data (no GPU required):

```bash
python -m pip install -r requirements.txt
python scripts/plot_results.py new_run
```

## Correctness Verification

Verified directly from `results/new_run/execution_log.txt` and `results/new_run/results.csv`:

- **Eight-element demonstration (`N = 8`, `B = 8`):** PASSED for both Hillis-Steele and Blelloch (inclusive and exclusive outputs match CPU).
- **Additional edge-case tests (`B = 256`):** 9/9 PASSED (`N = 0, 1, 7, 255, 256, 257, 513, 4097, 65537`) with signed values `(i % 11) - 5`.
- **Benchmark configurations:** **36/36 PASSED** across all 6 array sizes, 3 block sizes, and 2 GPU algorithms. Both inclusive and exclusive arrays are compared element-by-element against the CPU reference.

## Benchmark Methodology

- **Input generation:** Deterministic `std::mt19937(42)` with uniform integers in `[1, 10]`.
- **Array sizes ($N$):** `256`, `512`, `1024`, `65536`, `262144`, `1048576`.
- **Block sizes ($B$):** `256`, `512`, `1024`.
- **Warm-up and repetitions:** 1 warm-up execution followed by `REPEATS = 10` timed repetitions on both CPU (`std::chrono::high_resolution_clock`) and GPU (`cudaEventRecord` / `cudaEventElapsedTime`).
- **Timing scope:** GPU kernel timing measures the complete hierarchical scan and offset propagation (`execute()`) across 10 repetitions, **excluding** `cudaMalloc`, `cudaMemcpy` (Host-to-Device and Device-to-Host), and `cudaFree`.
- **Per-kernel profiling:** A separate `profile = true` pass runs after validation, recording individual `scan` and `offset` kernel times per level into `results/new_run/kernel_times.csv` with per-stage `cudaEventSynchronize`. Because of this extra synchronization overhead, per-kernel times do not sum directly to the primary `results.csv` kernel times.

## Experimental Results

Primary results from `results/new_run/results.csv` at a consistent block size of **256 threads/block**:

| Array Size ($N$) | CPU Time (ms) | Hillis-Steele (ms) | Hillis-Steele Speedup | Blelloch (ms) | Blelloch Speedup | Correctness |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 256 | 0.00016 | 0.0071744 | 0.0223x | 0.0054272 | 0.0295x | PASSED |
| 512 | 0.00028 | 0.0198656 | 0.0141x | 0.0204800 | 0.0137x | PASSED |
| 1,024 | 0.00051 | 0.0192320 | 0.0265x | 0.0221184 | 0.0231x | PASSED |
| 65,536 | 0.02908 | 0.0220160 | 1.3209x | 0.0264512 | 1.0994x | PASSED |
| 262,144 | 0.13129 | 0.0391104 | 3.3569x | 0.0429056 | 3.0600x | PASSED |
| 1,048,576 | 0.71570 | 0.0845728 | 8.4625x | 0.1257470 | 5.6916x | PASSED |

### Key Measured Highlights (All 36 Configurations)

- **Maximum Hillis-Steele speedup:** **8.6722x** at $N = 1{,}048{,}576$, $B = 512$ (`0.082528 ms` GPU vs `0.7157 ms` CPU).
- **Maximum Blelloch speedup:** **5.6916x** at $N = 1{,}048{,}576$, $B = 256$ (`0.125747 ms` GPU vs `0.7157 ms` CPU).
- **Best block size at $N = 1{,}048{,}576$:** `512` threads/block for Hillis-Steele (`0.082528 ms`); `256` threads/block for Blelloch (`0.125747 ms`).
- **Single-block crossover:** For $N = 512$ and $N = 1{,}024$, `B = 1024` is fastest (`0.0041984 ms` and `0.004096 ms` for Hillis-Steele) because the entire array fits in one block, avoiding multi-level `sums` scans and `addOffsets` launches.

*(The earlier baseline run is preserved in `results/original_run/`.)*

## Performance Visualization

![Execution Time vs Array Size](results/new_run/plots/execution_time.png)

![Block Size Comparison at N=1,048,576](results/new_run/plots/block_size.png)

![GPU Kernel Speedup vs Array Size](results/new_run/plots/speedup.png)

## Experimental Observations

1. **CPU wins on small inputs ($N \le 1{,}024$):** CPU sequential scan completes in sub-microsecond time (`0.00016–0.00051 ms`) from L1 cache, whereas GPU kernel launch overhead (`~4–20 µs` per kernel) dominates execution time.
2. **GPU scales better on large inputs ($N \ge 65{,}536$):** As $N$ grows, parallel execution across Streaming Multiprocessors amortizes launch latency, reaching up to `8.67x` kernel speedup at $N = 1{,}048{,}576$.
3. **Hillis-Steele outperforms Blelloch in practice:** Despite Blelloch having $O(N)$ work vs. $O(N \log B)$ for Hillis-Steele, Hillis-Steele is faster at all large sizes (`0.0825 ms` vs `0.1257 ms` best at $N = 1{,}048{,}576$). Hillis-Steele executes one loop of $\log_2 B$ steps with uniform, coalesced warp activity, whereas Blelloch executes $2 \log_2 B$ sequential barrier steps (up-sweep + down-sweep) with increasing thread divergence and strided shared-memory indexing (`2 * offset`).
4. **Work efficiency vs. wall-clock time:** On a modern GPU with high arithmetic throughput and 32-thread warps, extra arithmetic operations on already-active warp lanes cost less than doubling the number of `__syncthreads()` barriers and loop iterations.
5. **Effect of block size:** At $N = 1{,}048{,}576$, `B = 1024` is slowest for both algorithms (`0.1110 ms` Hillis-Steele, `0.1814 ms` Blelloch). Larger blocks increase the number of barrier steps ($\log_2 B = 10$ vs $8$) and can reduce occupancy per SM due to shared-memory and thread-slot limits.
6. **Shared-memory bank conflicts (theoretical):** Blelloch's strided indexing (`index = (tid + 1) * 2 * offset - 1`) accesses power-of-two strides that can cause 32-way shared-memory bank conflicts without padding. Note that bank conflicts were **not directly measured** with Nsight Compute (`ncu`) in this experiment and remain a theoretical explanation.

## Industry Applications

- **Stream Compaction:** Filtering sparse arrays or active elements by computing an exclusive prefix sum over a predicate bitmask to determine dense output indices.
- **Parallel Radix Sort:** Computing per-digit scatter offsets across thread blocks in GPU sorting pipelines (e.g., `cub::DeviceRadixSort`).
- **Output Position Allocation:** Variable-length parallel output generation in graph traversal (BFS/DFS frontiers), collision detection, and database query execution (`WHERE` / `JOIN` materialization).

## Limitations

- **Kernel-only speedup:** Reported speedups compare GPU kernel execution time against CPU time and exclude PCIe host-to-device and device-to-host memory transfers as well as `cudaMalloc`/`cudaFree`. End-to-end application speedup for a single-pass scan would be lower due to transfer overhead.
- **32-bit signed integer range:** Uses `int` (`int32_t`), so total prefix sums must fit within signed 32-bit limits without overflow.
- **Power-of-two block sizes:** The kernels assume `B` is a power of two (`256`, `512`, `1024`; `8` for the demo) and require a GPU supporting `1024` threads per block.
- **No hardware profiler metrics:** Shared-memory bank conflicts and SM occupancy were not directly profiled with Nsight Compute.

## Conclusion

All 36 benchmark configurations, the 8-element demonstration, and all 9 edge-case tests passed on the NVIDIA GeForce RTX 4050 Laptop GPU. While CPU scan is faster for small arrays ($N \le 1{,}024$) due to GPU kernel launch overhead, hierarchical GPU scan achieves up to **8.67x** kernel speedup at $N = 1{,}048{,}576$. Practically, Hillis-Steele outperforms Blelloch on this GPU despite higher asymptotic work because fewer synchronization barriers and lower control divergence outweigh Blelloch's $O(N)$ work efficiency at block sizes of 256–1024.
