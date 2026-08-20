#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t s = (call); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error code " << static_cast<int>(s) << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)

constexpr int TILE = 16;

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int row = blockIdx.y * TILE + threadIdx.y;
    const int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; ++t) {
        const int a_col = t * TILE + threadIdx.x;
        const int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

void matmul_cpu(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int N) {
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k) {
            const float a = A[i * N + k];
            for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
        }
}

float max_abs_error(const std::vector<float>& ref, const std::vector<float>& got) {
    float e = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) e = std::max(e, std::fabs(ref[i] - got[i]));
    return e;
}

template <typename LaunchFn>
float time_cuda_ms(LaunchFn launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

int main(int argc, char** argv) {
    int N = argc > 1 ? std::stoi(argv[1]) : 1024;
    int iters = argc > 2 ? std::stoi(argv[2]) : 50;
    int warmup = 5;
    if (N <= 0 || iters <= 0) return 1;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cerr << "GPU: " << prop.name << " | SMs: " << prop.multiProcessorCount
              << " | global memory: " << (prop.totalGlobalMem / (1024.0 * 1024 * 1024)) << " GiB\n";

    const size_t elements = static_cast<size_t>(N) * N;
    const size_t bytes = elements * sizeof(float);
    std::vector<float> A(elements), B(elements), C(elements), ref;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& x : A) x = dist(rng);
    for (auto& x : B) x = dist(rng);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    auto naive_launch = [&] { matmul_naive<<<grid, block>>>(dA, dB, dC, N); };
    auto tiled_launch = [&] { matmul_tiled<<<grid, block>>>(dA, dB, dC, N); };

    const float naive_ms = time_cuda_ms(naive_launch, warmup, iters);
    CUDA_CHECK(cudaGetLastError());
    const float tiled_ms = time_cuda_ms(tiled_launch, warmup, iters);
    CUDA_CHECK(cudaGetLastError());

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    const float alpha = 1.0f, beta = 0.0f;
    auto cublas_launch = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N,
                                 &alpha, dB, N, dA, N, &beta, dC, N));
    };
    const float cublas_ms = time_cuda_ms(cublas_launch, warmup, iters);

    // Correctness check using CPU reference only for moderate N.
    float err = -1.0f;
    if (N <= 512) {
        ref.assign(elements, 0.0f);
        matmul_cpu(A, B, ref, N);
        tiled_launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(C.data(), dC, bytes, cudaMemcpyDeviceToHost));
        err = max_abs_error(ref, C);
    }

    auto gflops = [N](float ms) {
        const double ops = 2.0 * static_cast<double>(N) * N * N;
        return ops / (ms * 1e6);
    };

    std::cout << "size,kernel,avg_ms,gflops,max_abs_error\n";
    std::cout << N << ",naive," << std::fixed << std::setprecision(4) << naive_ms << "," << gflops(naive_ms) << "," << err << "\n";
    std::cout << N << ",tiled," << tiled_ms << "," << gflops(tiled_ms) << "," << err << "\n";
    std::cout << N << ",cublas," << cublas_ms << "," << gflops(cublas_ms) << ",-1\n";

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(dA)); CUDA_CHECK(cudaFree(dB)); CUDA_CHECK(cudaFree(dC));
    return 0;
}
