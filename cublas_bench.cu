#include <iostream>
#include <vector>
#include <fstream>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(1); \
    } \
}

#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error: " << status << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(1); \
    } \
}

void benchmark_gemm(cublasHandle_t handle, int size, bool use_tf32, float& avg_ms, double& tflops, int warmup_iters = 10, int active_iters = 50) {
    int m = size, n = size, k = size;
    float alpha = 1.0f;
    float beta = 0.0f;

    float *d_A, *d_B, *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, m * k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_B, k * n * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_C, m * n * sizeof(float)));

    // Initialize with dummy data (setting memory to small values)
    CHECK_CUDA(cudaMemset(d_A, 0, m * k * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_B, 0, k * n * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_C, 0, m * n * sizeof(float)));

    cublasMath_t mode = use_tf32 ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH;
    CHECK_CUBLAS(cublasSetMathMode(handle, mode));

    cublasComputeType_t computeType = use_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;

    // Warmup
    for (int i = 0; i < warmup_iters; ++i) {
        if (use_tf32) {
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
                                      m, n, k,
                                      &alpha,
                                      d_A, CUDA_R_32F, m,
                                      d_B, CUDA_R_32F, k,
                                      &beta,
                                      d_C, CUDA_R_32F, m,
                                      computeType, CUBLAS_GEMM_DEFAULT));
        } else {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     m, n, k,
                                     &alpha,
                                     d_A, m,
                                     d_B, k,
                                     &beta,
                                     d_C, m));
        }
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < active_iters; ++i) {
        if (use_tf32) {
            CHECK_CUBLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
                                      m, n, k,
                                      &alpha,
                                      d_A, CUDA_R_32F, m,
                                      d_B, CUDA_R_32F, k,
                                      &beta,
                                      d_C, CUDA_R_32F, m,
                                      computeType, CUBLAS_GEMM_DEFAULT));
        } else {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     m, n, k,
                                     &alpha,
                                     d_A, m,
                                     d_B, k,
                                     &beta,
                                     d_C, m));
        }
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    
    avg_ms = ms / active_iters;
    double ops = 2.0 * (double)m * n * k;
    tflops = (ops / (avg_ms / 1000.0)) / 1e12;

    std::cout << (use_tf32 ? "TF32" : "FP32") << " | "
              << "Size: " << size << " | "
              << "Latency: " << avg_ms << " ms | "
              << "TFLOPS: " << tflops << std::endl;

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
}

int main() {
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    std::vector<int> sizes = {512, 1024, 2048, 4096, 8192};
    std::ofstream csv_file("cublas_results.csv");
    csv_file << "Size,Latency_FP32_ms,TFLOPS_FP32,Latency_TF32_ms,TFLOPS_TF32,Speedup\n";

    std::cout << "Starting cuBLAS Benchmark...\n";
    for (int size : sizes) {
        float ms_fp32 = 0, ms_tf32 = 0;
        double tflops_fp32 = 0, tflops_tf32 = 0;

        benchmark_gemm(handle, size, false, ms_fp32, tflops_fp32); // FP32
        benchmark_gemm(handle, size, true, ms_tf32, tflops_tf32);  // TF32
        
        double speedup = ms_fp32 / ms_tf32;
        csv_file << size << "," 
                 << ms_fp32 << "," << tflops_fp32 << ","
                 << ms_tf32 << "," << tflops_tf32 << ","
                 << speedup << "\n";
        
        std::cout << "Speedup: " << speedup << "x\n";
        std::cout << "--------------------------------------------------\n";
    }

    csv_file.close();
    CHECK_CUBLAS(cublasDestroy(handle));
    return 0;
}
