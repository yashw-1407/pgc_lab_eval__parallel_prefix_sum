
#include <iostream>
#include <vector>
#include <numeric>
#include <chrono>
#include <random>
#include <iomanip>
#include <fstream>
#include <cstdlib>
#include <cuda_runtime.h>
#include <filesystem>
#include <string>

using namespace std;

#define CUDA_CHECK(call) \
do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) \
             << " at line " << __LINE__ << endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)

const int REPEATS = 10;


// CPU REFERENCE SCAN

void cpuScan(
    const vector<int>& input,
    vector<int>& inclusive,
    vector<int>& exclusive
) {
    int n = static_cast<int>(input.size());

    partial_sum(
        input.begin(),
        input.end(),
        inclusive.begin()
    );

    if (n == 0) return;
    exclusive[0] = 0;

    for (int i = 1; i < n; i++) {
        exclusive[i] = inclusive[i - 1];
    }
}


// HILLIS-STEele BLOCK SCAN

template<int B>
__global__ void hillisScan(
    const int* input,
    int* inclusive,
    int* exclusive,
    int* blockSums,
    int n
) {
    __shared__ int s0[B];
    __shared__ int s1[B];

    int tid = threadIdx.x;
    int idx = blockIdx.x * B + tid;

    s0[tid] = idx < n ? input[idx] : 0;

    __syncthreads();

    int* src = s0;
    int* dst = s1;

    for (int offset = 1; offset < B; offset *= 2) {

        int value = src[tid];

        if (tid >= offset) {
            value += src[tid - offset];
        }

        dst[tid] = value;

        __syncthreads();

        int* temp = src;
        src = dst;
        dst = temp;
    }

    if (tid == 0) {
        blockSums[blockIdx.x] = src[B - 1];
    }

    if (idx < n) {
        inclusive[idx] = src[tid];

        exclusive[idx] =
            tid == 0 ? 0 : src[tid - 1];
    }
}


// BLELLOCH BLOCK SCAN

template<int B>
__global__ void blellochScan(
    const int* input,
    int* inclusive,
    int* exclusive,
    int* blockSums,
    int n
) {
    __shared__ int temp[B];

    int tid = threadIdx.x;
    int idx = blockIdx.x * B + tid;

    int value = idx < n ? input[idx] : 0;

    temp[tid] = value;

    __syncthreads();


    // UPSWEEP

    for (int offset = 1; offset < B; offset *= 2) {

        int index = (tid + 1) * 2 * offset - 1;

        if (index < B) {
            temp[index] += temp[index - offset];
        }

        __syncthreads();
    }


    // SAVE BLOCK SUM AND RESET ROOT

    if (tid == 0) {
        blockSums[blockIdx.x] = temp[B - 1];
        temp[B - 1] = 0;
    }

    __syncthreads();


    // DOWNSWEEP

    for (int offset = B / 2; offset > 0; offset /= 2) {

        int index = (tid + 1) * 2 * offset - 1;

        if (index < B) {

            int value = temp[index - offset];

            temp[index - offset] = temp[index];

            temp[index] += value;
        }

        __syncthreads();
    }


    if (idx < n) {

        exclusive[idx] = temp[tid];

        inclusive[idx] = temp[tid] + value;
    }
}


// ADD OFFSETS FROM HIGHER LEVEL

__global__ void addOffsets(
    int* inclusive,
    int* exclusive,
    const int* blockOffsets,
    int n,
    int B
) {
    int idx = blockIdx.x * B + threadIdx.x;

    if (idx < n) {

        int offset = blockOffsets[blockIdx.x];

        inclusive[idx] += offset;

        exclusive[idx] += offset;
    }
}


// HIERARCHICAL LEVEL STRUCTURE

struct ScanLevel {

    int n;
    int blocks;

    int* inclusive;
    int* exclusive;
    int* sums;
};


// COMPLETE HIERARCHICAL GPU SCAN

template<int B, bool HILLIS>
void runGPU(
    const vector<int>& input,
    vector<int>& inclusive,
    vector<int>& exclusive,
    float& gpuTime, bool profile = false
) {
    int n = static_cast<int>(input.size());

    if (n == 0) { gpuTime = 0; return; }

    int* d_input;
    int* d_inc;
    int* d_exc;

    size_t bytes = static_cast<size_t>(n) * sizeof(int);

    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_inc, bytes));
    CUDA_CHECK(cudaMalloc(&d_exc, bytes));

    CUDA_CHECK(cudaMemcpy(
        d_input,
        input.data(),
        bytes,
        cudaMemcpyHostToDevice
    ));


    // BUILD ALL HIERARCHICAL LEVELS

    vector<ScanLevel> levels;

    ScanLevel first;

    first.n = n;
    first.blocks = (n + B - 1) / B;
    first.inclusive = d_inc;
    first.exclusive = d_exc;

    CUDA_CHECK(cudaMalloc(
        &first.sums,
        static_cast<size_t>(first.blocks) * sizeof(int)
    ));

    levels.push_back(first);


    // KEEP BUILDING LEVELS UNTIL ONE BLOCK REMAINS

    while (levels.back().blocks > 1) {

        ScanLevel next;

        next.n = levels.back().blocks;

        next.blocks = (next.n + B - 1) / B;

        CUDA_CHECK(cudaMalloc(
            &next.inclusive,
            static_cast<size_t>(next.n) * sizeof(int)
        ));

        CUDA_CHECK(cudaMalloc(
            &next.exclusive,
            static_cast<size_t>(next.n) * sizeof(int)
        ));

        CUDA_CHECK(cudaMalloc(
            &next.sums,
            static_cast<size_t>(next.blocks) * sizeof(int)
        ));

        levels.push_back(next);
    }


    // EXECUTE ALL LEVELS

    auto execute = [&](vector<float>* stageTimes = nullptr) {
        cudaEvent_t a{}, b{};
        size_t stage = 0;
        if (stageTimes) { CUDA_CHECK(cudaEventCreate(&a)); CUDA_CHECK(cudaEventCreate(&b)); }
        auto beginStage = [&]() { if (stageTimes) CUDA_CHECK(cudaEventRecord(a)); };
        auto endStage = [&]() {
            if (!stageTimes) return;
            CUDA_CHECK(cudaEventRecord(b)); CUDA_CHECK(cudaEventSynchronize(b));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));
            (*stageTimes)[stage++] += ms;
        };

        // BOTTOM-UP LOCAL SCANS

        for (size_t i = 0; i < levels.size(); i++) {

            const int* levelInput =
                (i == 0)
                ? d_input
                : levels[i - 1].sums;

            ScanLevel& level = levels[i];

            beginStage();
            if constexpr (HILLIS) {

                hillisScan<B><<<level.blocks, B>>>(
                    levelInput,
                    level.inclusive,
                    level.exclusive,
                    level.sums,
                    level.n
                );
            }
            else {

                blellochScan<B><<<level.blocks, B>>>(
                    levelInput,
                    level.inclusive,
                    level.exclusive,
                    level.sums,
                    level.n
                );
            }

            CUDA_CHECK(cudaGetLastError());
            endStage();
        }


        // TOP-DOWN OFFSET PROPAGATION

        for (int i = static_cast<int>(levels.size()) - 2;
             i >= 0;
             i--) {

            ScanLevel& current = levels[i];

            ScanLevel& upper = levels[i + 1];

            beginStage();
            addOffsets<<<current.blocks, B>>>(
                current.inclusive,
                current.exclusive,
                upper.exclusive,
                current.n,
                B
            );

            CUDA_CHECK(cudaGetLastError());
            endStage();
        }
        if (stageTimes) { CUDA_CHECK(cudaEventDestroy(a)); CUDA_CHECK(cudaEventDestroy(b)); }
    };


    // INITIAL EXECUTION

    execute();

    CUDA_CHECK(cudaDeviceSynchronize());


    // GPU TIMING

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < REPEATS; i++) {
        execute();
    }

    CUDA_CHECK(cudaEventRecord(stop));

    CUDA_CHECK(cudaEventSynchronize(stop));

    float total = 0;

    CUDA_CHECK(cudaEventElapsedTime(
        &total,
        start,
        stop
    ));

    gpuTime = total / REPEATS;


    // COPY FINAL RESULTS TO CPU

    CUDA_CHECK(cudaMemcpy(
        inclusive.data(),
        d_inc,
        bytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        exclusive.data(),
        d_exc,
        bytes,
        cudaMemcpyDeviceToHost
    ));


    // Separate per-kernel timing pass for benchmark sizes, after validation.
    if (profile) {
        vector<int> ci(n), ce(n); cpuScan(input, ci, ce);
        if (ci != inclusive || ce != exclusive) { cerr << "Stage profiling correctness failed" << endl; exit(EXIT_FAILURE); }
        vector<float> times(2*levels.size()-1,0.0f);
        for (int r=0;r<REPEATS;++r) execute(&times);
        ofstream stageFile("results/new_run/kernel_times.csv", ios::app);
        if (!stageFile) { cerr << "Cannot open kernel_times.csv" << endl; exit(EXIT_FAILURE); }
        size_t k=0;
        for (size_t i=0;i<levels.size();++i,++k)
            stageFile << n << ',' << B << ',' << (HILLIS ? "Hillis-Steele" : "Blelloch") << ",scan," << i << ',' << times[k]/REPEATS << '\n';
        for (int i=static_cast<int>(levels.size())-2;i>=0;--i,++k)
            stageFile << n << ',' << B << ',' << (HILLIS ? "Hillis-Steele" : "Blelloch") << ",offset," << i << ',' << times[k]/REPEATS << '\n';
    }
    // CLEANUP

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    for (size_t i = 0; i < levels.size(); i++) {

        if (i > 0) {

            CUDA_CHECK(cudaFree(levels[i].inclusive));

            CUDA_CHECK(cudaFree(levels[i].exclusive));
        }

        CUDA_CHECK(cudaFree(levels[i].sums));
    }

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_inc));
    CUDA_CHECK(cudaFree(d_exc));
}


// BENCHMARK

template<int B>
void benchmark(
    const vector<int>& input,
    const vector<int>& cpuInc,
    const vector<int>& cpuExc,
    double cpuTime,
    ofstream& file
) {
    int n = static_cast<int>(input.size());

    vector<int> gpuInc(n);
    vector<int> gpuExc(n);

    float hillisTime = 0;
    float blellochTime = 0;


    // HILLIS-STEele

    runGPU<B, true>(
        input,
        gpuInc,
        gpuExc,
        hillisTime, true
    );

    bool hillisCorrect =
        gpuInc == cpuInc && gpuExc == cpuExc;

    cout << "Hillis-Steele | Block " << B
         << " | GPU: " << fixed << setprecision(4)
         << hillisTime
         << " ms | "
         << (hillisCorrect ? "PASSED" : "FAILED")
         << endl;

    if (!hillisCorrect) { cerr << "Hillis-Steele correctness failed\n"; exit(EXIT_FAILURE); }
    file << n << ","
         << cpuTime << ",Hillis-Steele,"
         << B << ","
         << hillisTime << ","
         << cpuTime / hillisTime << ","
         << (hillisCorrect ? "PASSED" : "FAILED")
         << "\n";


    // BLELLOCH

    runGPU<B, false>(
        input,
        gpuInc,
        gpuExc,
        blellochTime, true
    );

    bool blellochCorrect =
        gpuInc == cpuInc && gpuExc == cpuExc;

    cout << "Blelloch      | Block " << B
         << " | GPU: " << fixed << setprecision(4)
         << blellochTime
         << " ms | "
         << (blellochCorrect ? "PASSED" : "FAILED")
         << endl;

    if (!blellochCorrect) { cerr << "Blelloch correctness failed\n"; exit(EXIT_FAILURE); }
    file << n << ","
         << cpuTime << ",Blelloch,"
         << B << ","
         << blellochTime << ","
         << cpuTime / blellochTime << ","
         << (blellochCorrect ? "PASSED" : "FAILED")
         << "\n";


    if (!hillisCorrect || !blellochCorrect) {

        cerr << "\nSCAN CORRECTNESS FAILED!" << endl;

        exit(EXIT_FAILURE);
    }
}


// MAIN

int main() {

    // CREATE RESULTS DIRECTORY IF NEEDED

    std::filesystem::create_directories("results/new_run");


    // GPU INFORMATION

    cudaDeviceProp prop;

    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    cout << "\nPARALLEL PREFIX SUM EXPERIMENT\n";

    cout << "GPU: " << prop.name << endl;

    cout << "Compute Capability: "
         << prop.major << "."
         << prop.minor << endl;


    std::cout << "Warm-up: 1 GPU execution; repeats: " << REPEATS << "\n";
    std::cout << "Timing includes all scan/offset kernels; excludes allocation and transfers.\n";
    if (prop.maxThreadsPerBlock < 1024) {
        std::cerr << "This experiment requires support for 1024 threads per block.\n";
        return 1;
    }
    // CP1: show both outputs for the eight-element example
    {
        vector<int> input{3,1,7,0,4,1,6,3};
        vector<int> ci(8), ce(8), gi(8), ge(8);
        auto print = [](const char* name, const vector<int>& v) {
            cout << name; for (int x : v) cout << x << ' '; cout << '\n';
        };
        cpuScan(input, ci, ce);
        print("Input:             ", input);
        print("CPU inclusive:     ", ci); print("CPU exclusive:     ", ce);
        float t;
        runGPU<8,true>(input, gi, ge, t);
        print("Hillis inclusive:  ", gi); print("Hillis exclusive:  ", ge);
        if (gi != ci || ge != ce) return 1;
        runGPU<8,false>(input, gi, ge, t);
        print("Blelloch inclusive:", gi); print("Blelloch exclusive:", ge);
        if (gi != ci || ge != ce) return 1;
        cout << "Eight-element correctness: PASSED\n";
    }
    // Additional correctness tests (not included in benchmark CSV)
    for (int n : {0,1,7,255,256,257,513,4097,65537}) {
        vector<int> input(n), ci(n), ce(n), gi(n), ge(n);
        for (int i=0;i<n;++i) input[i] = (i % 11) - 5;
        cpuScan(input,ci,ce);
        float t;
        runGPU<256,true>(input,gi,ge,t);
        if (gi != ci || ge != ce) { cerr << "Hillis edge test failed: " << n << endl; return 1; }
        runGPU<256,false>(input,gi,ge,t);
        if (gi != ci || ge != ce) { cerr << "Blelloch edge test failed: " << n << endl; return 1; }
        cout << "Edge test N=" << n << ": PASSED\n";
    }
    // ARRAY SIZES

    vector<int> sizes = {
        256,
        512,
        1024,
        65536,
        262144,
        1048576
    };


    // BLOCK SIZES

    ofstream file("results/new_run/results.csv");

    if (!file.is_open()) {

        cerr << "Cannot create results.csv" << endl;

        return 1;
    }

    file << "Array Size,CPU Time (ms),Algorithm,"
         << "Block Size,GPU Kernel Time (ms),"
         << "Speedup,Correctness\n";


    { ofstream stages("results/new_run/kernel_times.csv");
      if (!stages) return 1;
      stages << "Array Size,Block Size,Algorithm,Stage,Level,Average Time (ms)\n"; }

    // RANDOM INPUT

    mt19937 rng(42);

    uniform_int_distribution<int> dist(1, 10);


    // RUN EXPERIMENTS

    for (int n : sizes) {

        cout << "\n================================\n";

        cout << "ARRAY SIZE: " << n << endl;

        cout << "================================\n";


        vector<int> input(n);

        for (int& x : input) {
            x = dist(rng);
        }


        // CPU REFERENCE

        vector<int> cpuInc(n);
        vector<int> cpuExc(n);

        cpuScan(input, cpuInc, cpuExc); // CPU warm-up
        double cpuTotal = 0;

        for (int r = 0; r < REPEATS; r++) {

            auto start = chrono::high_resolution_clock::now();

            cpuScan(input, cpuInc, cpuExc);

            auto stop = chrono::high_resolution_clock::now();

            cpuTotal += chrono::duration<double, milli>(
                stop - start
            ).count();
        }

        double cpuTime = cpuTotal / REPEATS;

        cout << "CPU Time: " << fixed
             << setprecision(4)
             << cpuTime << " ms\n";


        // TEST ALL THREE BLOCK SIZES

        benchmark<256>(
            input, cpuInc, cpuExc, cpuTime, file
        );

        benchmark<512>(
            input, cpuInc, cpuExc, cpuTime, file
        );

        benchmark<1024>(
            input, cpuInc, cpuExc, cpuTime, file
        );
    }


    file.close();


    cout << "\n================================\n";

    cout << "EXPERIMENT COMPLETED\n";

    cout << "All configurations tested.\n";

    cout << "Results: results/new_run/results.csv\n";

    cout << "================================\n";


    return 0;
}
