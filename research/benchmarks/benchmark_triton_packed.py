"""
Benchmark Triton Packed Ternary GEMM Kernel.
Compares FusedPackedTernaryLinear (Triton kernel) against standard BitLinear (unpacked)
and nn.Linear (FP32 baseline) across various batch sizes and sequence lengths.
"""
import os
import gc
import sys
import time
import torch
import torch.nn as nn

# Ensure neuro_symbolic is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from neuro_symbolic import BitLinear, pack_ternary, pack_2bit, FusedPackedTernaryLinear, FusedPacked2BitLinear

# Configure sweep dimensions
D_IN = 2048
D_OUT = 2048
N_WARMUP = 10
N_ITERS = 50

def run_benchmark(device):
    print("=" * 70)
    print(f"Benchmarking Packed vs Unpacked GEMM on {device}...")
    print(f"Shapes: in_features={D_IN}, out_features={D_OUT}")
    print("=" * 70)
    
    # We will sweep B (batch size) and T (sequence length)
    # Combined as a single batch dimension B*T
    configs = [
        (1, 128),
        (4, 512),
        (8, 1024),
        (16, 2048),
    ]
    
    print(f"{'B':<4} | {'T':<6} | {'Layer Type':<30} | {'FW Latency (ms)':<16} | {'BW Latency (ms)':<16} | {'Peak VRAM (MB)':<14}")
    print("-" * 96)
    
    for B, T in configs:
        x = torch.randn(B, T, D_IN, device=device, requires_grad=True)
        
        # 1. Standard nn.Linear (FP32)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mem_start = torch.cuda.memory_allocated()
        
        layer_fp32 = nn.Linear(D_IN, D_OUT, bias=False).to(device)
        # Warmup
        for _ in range(N_WARMUP):
            out = layer_fp32(x)
            loss = out.sum()
            loss.backward()
            layer_fp32.zero_grad()
            x.grad = None
            
        # Time FW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_fp32(x)
        torch.cuda.synchronize()
        fw_time_fp32 = (time.perf_counter() - t0) * 1000 / N_ITERS
        
        # Time BW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_fp32(x)
            loss = out.sum()
            loss.backward()
            layer_fp32.zero_grad()
            x.grad = None
        torch.cuda.synchronize()
        bw_time_fp32 = (time.perf_counter() - t0) * 1000 / N_ITERS - fw_time_fp32
        
        peak_vram_fp32 = (torch.cuda.max_memory_allocated() - mem_start) / (1024 * 1024)
        
        # Clean up
        del layer_fp32, out, loss
        
        # 2. Standard BitLinear (Unpacked float ternary)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mem_start = torch.cuda.memory_allocated()
        
        layer_bit = BitLinear(D_IN, D_OUT, bias=False, apply_rmsnorm=False).to(device)
        for _ in range(N_WARMUP):
            out = layer_bit(x)
            loss = out.sum()
            loss.backward()
            layer_bit.zero_grad()
            x.grad = None
            
        # Time FW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_bit(x)
        torch.cuda.synchronize()
        fw_time_bit = (time.perf_counter() - t0) * 1000 / N_ITERS
        
        # Time BW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_bit(x)
            loss = out.sum()
            loss.backward()
            layer_bit.zero_grad()
            x.grad = None
        torch.cuda.synchronize()
        bw_time_bit = (time.perf_counter() - t0) * 1000 / N_ITERS - fw_time_bit
        
        peak_vram_bit = (torch.cuda.max_memory_allocated() - mem_start) / (1024 * 1024)
        
        # Clean up
        del layer_bit, out, loss
        
        # 3. FusedPackedTernaryLinear (Triton Packed Ternary)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mem_start = torch.cuda.memory_allocated()
        
        layer_packed = FusedPackedTernaryLinear(D_IN, D_OUT, bias=False).to(device)
        # Mock pack
        w_ternary = torch.randint(-1, 2, (D_OUT, D_IN), dtype=torch.float32, device=device)
        packed = pack_ternary(w_ternary)
        layer_packed.load_packed_weights(packed, 0.5)
        
        for _ in range(N_WARMUP):
            out = layer_packed(x)
            loss = out.sum()
            loss.backward()
            layer_packed.zero_grad()
            x.grad = None
            
        # Time FW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_packed(x)
        torch.cuda.synchronize()
        fw_time_packed = (time.perf_counter() - t0) * 1000 / N_ITERS
        
        # Time BW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_packed(x)
            loss = out.sum()
            loss.backward()
            layer_packed.zero_grad()
            x.grad = None
        torch.cuda.synchronize()
        bw_time_packed = (time.perf_counter() - t0) * 1000 / N_ITERS - fw_time_packed
        
        peak_vram_packed = (torch.cuda.max_memory_allocated() - mem_start) / (1024 * 1024)
        
        # Clean up
        del layer_packed, out, loss, w_ternary, packed
        
        # 4. FusedPacked2BitLinear (Triton Packed 2-Bit)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        mem_start = torch.cuda.memory_allocated()
        
        layer_packed_2bit = FusedPacked2BitLinear(D_IN, D_OUT, bias=False).to(device)
        w_ternary = torch.randint(-1, 2, (D_OUT, D_IN), dtype=torch.float32, device=device)
        packed_2bit_data = pack_2bit(w_ternary)
        layer_packed_2bit.load_packed_weights(packed_2bit_data, 0.5)
        
        for _ in range(N_WARMUP):
            out = layer_packed_2bit(x)
            loss = out.sum()
            loss.backward()
            layer_packed_2bit.zero_grad()
            x.grad = None
            
        # Time FW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_packed_2bit(x)
        torch.cuda.synchronize()
        fw_time_packed_2bit = (time.perf_counter() - t0) * 1000 / N_ITERS
        
        # Time BW
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_ITERS):
            out = layer_packed_2bit(x)
            loss = out.sum()
            loss.backward()
            layer_packed_2bit.zero_grad()
            x.grad = None
        torch.cuda.synchronize()
        bw_time_packed_2bit = (time.perf_counter() - t0) * 1000 / N_ITERS - fw_time_packed_2bit
        
        peak_vram_packed_2bit = (torch.cuda.max_memory_allocated() - mem_start) / (1024 * 1024)
        
        # Clean up
        del layer_packed_2bit, out, loss, w_ternary, packed_2bit_data
        
        # Print results
        print(f"{B:<4} | {T:<6} | {'nn.Linear (FP32)':<30} | {fw_time_fp32:<16.2f} | {bw_time_fp32:<16.2f} | {peak_vram_fp32:<14.2f}")
        print(f"{B:<4} | {T:<6} | {'BitLinear (Unpacked Ternary)':<30} | {fw_time_bit:<16.2f} | {bw_time_bit:<16.2f} | {peak_vram_bit:<14.2f}")
        print(f"{B:<4} | {T:<6} | {'FusedPackedLinear (Triton)':<30} | {fw_time_packed:<16.2f} | {bw_time_packed:<16.2f} | {peak_vram_packed:<14.2f}")
        print(f"{B:<4} | {T:<6} | {'FusedPacked2BitLinear (Triton)':<30} | {fw_time_packed_2bit:<16.2f} | {bw_time_packed_2bit:<16.2f} | {peak_vram_packed_2bit:<14.2f}")
        print("-" * 96)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        run_benchmark(device)
    else:
        print("Triton benchmarking requires a CUDA GPU.")
