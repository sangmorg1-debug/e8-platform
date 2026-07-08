"""
2B Parameter Model Study & Weight Packing Verification script for Project N.
Profiles VRAM requirements and verifies correctness of base-3 and 2-bit weight packing
at 2.0B parameter model layer dimensions.
"""
import os
import gc
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure neuro_symbolic is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from neuro_symbolic import (
    BitLinear, 
    pack_ternary, 
    unpack_ternary, 
    pack_2bit, 
    unpack_2bit,
    BlockCyclingOptimizer
)

# Configuration for the 2B parameter model configuration
CONFIG_2B = {
    "d_model": 2048,
    "n_layers": 28,
    "n_heads": 16,
    "d_hidden": 5632,
    "vocab_size": 32000,
    "max_seq_len": 2048,
}

BATCH_SIZE = 2
SEQ_LEN = 512

def format_size(bytes_val: float) -> str:
    if bytes_val >= 1024**3:
        return f"{bytes_val / 1024**3:.2f} GB"
    return f"{bytes_val / 1024**2:.2f} MB"

class Simple2BBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, use_checkpoint: bool = True):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.q_proj = BitLinear(d_model, d_model, bias=False, use_checkpoint=use_checkpoint)
        self.k_proj = BitLinear(d_model, d_model, bias=False, use_checkpoint=use_checkpoint)
        self.v_proj = BitLinear(d_model, d_model, bias=False, use_checkpoint=use_checkpoint)
        self.o_proj = BitLinear(d_model, d_model, bias=False, use_checkpoint=use_checkpoint)
        
        self.ffn_norm = nn.LayerNorm(d_model)
        self.fc1 = BitLinear(d_model, d_hidden, bias=False, use_checkpoint=use_checkpoint)
        self.fc2 = BitLinear(d_hidden, d_model, bias=False, use_checkpoint=use_checkpoint)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention
        norm_x = self.attn_norm(x)
        B, T, D = norm_x.shape
        q = self.q_proj(norm_x).view(B, T, 16, D // 16).transpose(1, 2)
        k = self.k_proj(norm_x).view(B, T, 16, D // 16).transpose(1, 2)
        v = self.v_proj(norm_x).view(B, T, 16, D // 16).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(attn_out)
        
        # FFN
        norm_x = self.ffn_norm(x)
        x = x + self.fc2(F.gelu(self.fc1(norm_x)))
        return x

def run_block_profiling(device):
    print("=" * 60)
    print(f"Profiling 1 Layer of 2B model configuration on {device}...")
    print(f"Config: d_model={CONFIG_2B['d_model']}, d_hidden={CONFIG_2B['d_hidden']}, layers={CONFIG_2B['n_layers']}")
    print("=" * 60)
    
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    
    block = Simple2BBlock(
        d_model=CONFIG_2B["d_model"],
        n_heads=CONFIG_2B["n_heads"],
        d_hidden=CONFIG_2B["d_hidden"],
        use_checkpoint=True
    ).to(device)
    
    layer_params = sum(p.numel() for p in block.parameters())
    layer_weight_bytes = sum(p.numel() * p.element_size() for p in block.parameters())
    
    post_inst_mem = torch.cuda.memory_allocated() if device.type == "cuda" else 0
    actual_inst_bytes = post_inst_mem - base_mem
    
    print(f"Layer parameters: {layer_params:,}")
    print(f"Layer weight memory: {format_size(actual_inst_bytes)} (Float32)")
    
    x = torch.randn(BATCH_SIZE, SEQ_LEN, CONFIG_2B["d_model"], device=device, requires_grad=True)
    
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out = block(x)
    
    peak_forward = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    activation_vram = peak_forward - post_inst_mem
    print(f"Activation VRAM (Forward with Gradient Checkpointing): {format_size(activation_vram)}")
    
    loss = out.sum()
    loss.backward()
    
    peak_backward = torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in block.parameters() if p.grad is not None)
    print(f"Gradient VRAM (1 layer): {format_size(grad_bytes)}")
    
    standard_adam_state_bytes = layer_params * 8
    
    del block, x, out, loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        
    return {
        "layer_params": layer_params,
        "layer_weight_bytes": layer_weight_bytes,
        "activation_vram": activation_vram,
        "grad_bytes": grad_bytes,
        "standard_adam_state_bytes": standard_adam_state_bytes
    }

def verify_packing_correctness():
    print("\n" + "=" * 60)
    print("Verifying Weight Packing/Unpacking correctness at 2B Dimensions...")
    print("=" * 60)
    
    # 2B layer weight shapes
    shapes = [
        (CONFIG_2B["d_model"], CONFIG_2B["d_model"]),       # Attention Q/K/V/O projs (2048 x 2048)
        (CONFIG_2B["d_hidden"], CONFIG_2B["d_model"]),      # FFN gate/up projs (5632 x 2048)
    ]
    
    for shape in shapes:
        print(f"Testing shape: {shape[0]} x {shape[1]} (elements: {shape[0]*shape[1]:,})")
        # Generate random ternary weights
        w = torch.randint(-1, 2, shape, dtype=torch.float32)
        
        # 1. Test base-3 ternary packing
        print("  - Base-3 Ternary Packing...")
        packed_ternary = pack_ternary(w)
        unpacked_ternary = unpack_ternary(packed_ternary, w.numel()).view(shape)
        assert torch.equal(w, unpacked_ternary), f"Ternary unpack failed for shape {shape}"
        print(f"    * Passed. Compressed size: {format_size(packed_ternary.numel())}")
        
        # 2. Test 2-bit packing
        print("  - 2-Bit Packing...")
        packed_2bit = pack_2bit(w)
        unpacked_2bit = unpack_2bit(packed_2bit, w.numel()).view(shape)
        assert torch.equal(w, unpacked_2bit), f"2-bit unpack failed for shape {shape}"
        print(f"    * Passed. Compressed size: {format_size(packed_2bit.numel())}")
        
    print("All weight packing verifications PASSED losslessly at 2B scale.")

def project_full_model(profile):
    print("\n" + "=" * 60)
    print(f"Projecting Full 2B Model ({CONFIG_2B['n_layers']} Layers)")
    print("=" * 60)
    
    n_layers = CONFIG_2B["n_layers"]
    vocab_size = CONFIG_2B["vocab_size"]
    d_model = CONFIG_2B["d_model"]
    
    emb_params = vocab_size * d_model
    lm_head_params = vocab_size * d_model
    pos_emb_params = CONFIG_2B["max_seq_len"] * d_model
    
    layer_params = profile["layer_params"]
    total_params = (n_layers * layer_params) + emb_params + lm_head_params + pos_emb_params
    
    bf16_disk_bytes = total_params * 2
    
    # Packing: Embeddings -> 8-bit, Positional -> 16-bit, Linears -> base-3 ternary (1.6-bit)
    emb_footprint = emb_params * 1
    pos_footprint = pos_emb_params * 2
    ternary_params = total_params - emb_params - pos_emb_params
    ternary_footprint = ternary_params / 5
    packed_disk_bytes = ternary_footprint + emb_footprint + pos_footprint
    compression_ratio = bf16_disk_bytes / packed_disk_bytes
    
    # VRAM Projections
    weight_vram = total_params * 2
    act_vram = profile["activation_vram"]
    grad_vram_standard = total_params * 2
    grad_vram_block_cycle = layer_params * 2
    opt_vram_standard = total_params * 8
    opt_vram_block_cycle = layer_params * 8
    
    total_vram_standard = weight_vram + act_vram + grad_vram_standard + opt_vram_standard
    total_vram_block_cycle = weight_vram + act_vram + grad_vram_block_cycle + opt_vram_block_cycle
    
    print(f"Total Parameters at 2B configuration: {total_params:,}")
    print(f"  - BF16 Baseline disk footprint: {format_size(bf16_disk_bytes)}")
    print(f"  - Packed Ternary + E8 disk footprint: {format_size(packed_disk_bytes)}")
    print(f"  - Compression Ratio: {compression_ratio:.2f}x")
    print(f"  - Standard Training VRAM (Adam, no BlockCycling): {format_size(total_vram_standard)}")
    print(f"  - Block-Cycling Training VRAM: {format_size(total_vram_block_cycle)}")
    print(f"  - VRAM Savings: {format_size(total_vram_standard - total_vram_block_cycle)} "
          f"({(1.0 - total_vram_block_cycle/total_vram_standard)*100:.1f}% reduction)")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        profile = run_block_profiling(device)
    else:
        print("CUDA is not available. Running mathematical simulation based on configuration...")
        layer_p = 4 * CONFIG_2B["d_model"]**2 + 2 * CONFIG_2B["d_model"] * CONFIG_2B["d_hidden"]
        profile = {
            "layer_params": layer_p,
            "layer_weight_bytes": layer_p * 4,
            "activation_vram": 256 * 1024 * 1024,
            "grad_bytes": layer_p * 2,
            "standard_adam_state_bytes": layer_p * 8
        }
        
    project_full_model(profile)
    verify_packing_correctness()

if __name__ == "__main__":
    main()
