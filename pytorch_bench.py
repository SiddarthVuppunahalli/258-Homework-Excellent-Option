import torch
import time
import pandas as pd
import os

def benchmark_gemm(size, tf32_enabled, warmup_iters=10, active_iters=50):
    M = N = K = size
    
    # Enable or disable TF32
    torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
    # Also for cudnn, though we use matmul here
    torch.backends.cudnn.allow_tf32 = tf32_enabled

    # Create dummy matrices
    # For a fully connected layer: Y = X @ W^T
    # Let X be (M, K) and W be (N, K). So X @ W.t() gives (M, N).
    # Using nn.Linear(K, N, bias=False)
    layer = torch.nn.Linear(K, N, bias=False).cuda()
    X = torch.randn(M, K, device='cuda', dtype=torch.float32)

    # Warmup
    for _ in range(warmup_iters):
        _ = layer(X)
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(active_iters):
        _ = layer(X)
    end_event.record()

    torch.cuda.synchronize()

    # Time in milliseconds
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_ms = total_time_ms / active_iters

    # Calculate TFLOPS
    # 2 * M * N * K operations per GEMM
    ops = 2.0 * M * N * K
    avg_time_s = avg_time_ms / 1000.0
    tflops = (ops / avg_time_s) / 1e12

    return avg_time_ms, tflops

def main():
    if not torch.cuda.is_available():
        print("CUDA is not available. Exiting.")
        return

    print("GPU:", torch.cuda.get_device_name(0))

    sizes = [512, 1024, 2048, 4096, 8192]
    # To really push Tensor Cores, you can go even higher on beefy GPUs
    
    results = []

    for size in sizes:
        print(f"Benchmarking size M=N=K={size}...")
        
        # Mode 1: CUDA Core Baseline (TF32 Disabled)
        time_fp32, tflops_fp32 = benchmark_gemm(size, tf32_enabled=False)
        
        # Mode 2: Tensor Core (TF32 Enabled)
        time_tf32, tflops_tf32 = benchmark_gemm(size, tf32_enabled=True)
        
        speedup = time_fp32 / time_tf32
        
        results.append({
            "Size": size,
            "Latency_FP32_ms": time_fp32,
            "TFLOPS_FP32": tflops_fp32,
            "Latency_TF32_ms": time_tf32,
            "TFLOPS_TF32": tflops_tf32,
            "Speedup": speedup
        })
        
        print(f"  FP32: {time_fp32:.2f} ms ({tflops_fp32:.2f} TFLOPS)")
        print(f"  TF32: {time_tf32:.2f} ms ({tflops_tf32:.2f} TFLOPS)")
        print(f"  Speedup: {speedup:.2f}x\n")

    df = pd.DataFrame(results)
    df.to_csv("pytorch_results.csv", index=False)
    print("Saved results to pytorch_results.csv")

if __name__ == "__main__":
    # Ensure reproducibility where possible
    torch.manual_seed(42)
    main()
