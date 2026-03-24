import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_benchmark(csv_file, title_prefix):
    if not os.path.exists(csv_file):
        print(f"{csv_file} not found. Skipping plot.")
        return
    
    df = pd.read_csv(csv_file)
    sizes = df["Size"]
    
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(f"{title_prefix} Performance (FP32 vs TF32)", fontsize=16)
    
    # Latency Plot
    axes[0].plot(sizes, df["Latency_FP32_ms"], marker='o', label='CUDA Core (FP32)')
    axes[0].plot(sizes, df["Latency_TF32_ms"], marker='s', label='Tensor Core (TF32)')
    axes[0].set_xlabel('Matrix Size (M=N=K)')
    axes[0].set_ylabel('Latency (ms)')
    axes[0].set_title('Latency Comparison')
    axes[0].grid(True)
    axes[0].legend()
    
    # TFLOPS Plot
    axes[1].plot(sizes, df["TFLOPS_FP32"], marker='o', label='CUDA Core (FP32)')
    axes[1].plot(sizes, df["TFLOPS_TF32"], marker='s', label='Tensor Core (TF32)')
    axes[1].set_xlabel('Matrix Size (M=N=K)')
    axes[1].set_ylabel('Throughput (TFLOPS)')
    axes[1].set_title('Throughput Comparison')
    axes[1].grid(True)
    axes[1].legend()
    
    # Operations
    axes[2].bar(["TF32", "FP32"], [df["TFLOPS_TF32"].max(), df["TFLOPS_FP32"].max()], color=['orange', 'blue'])
    axes[2].set_ylabel('Peak TFLOPS')
    axes[2].set_title('Peak Throughput comparison')
    
    # Speedup Plot
    axes[3].plot(sizes, df["Speedup"], marker='^', color='green', label='Speedup (latency fp32/tf32)')
    axes[3].axhline(y=1.0, color='r', linestyle='--', label='1x Baseline')
    axes[3].set_xlabel('Matrix Size (M=N=K)')
    axes[3].set_ylabel('Speedup Factor')
    axes[3].set_title('TF32 Speedup over FP32')
    axes[3].grid(True)
    axes[3].legend()
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    filename = f"{title_prefix.lower()}_benchmark.png"
    plt.savefig(filename)
    print(f"Saved plot: {filename}")
    plt.close()

if __name__ == "__main__":
    plot_benchmark("pytorch_results.csv", "PyTorch")
    plot_benchmark("cublas_results.csv", "cuBLAS")
