# Windows 11 Triton Kernel Compilation Recipe

This recipe outlines the necessary environment hygiene and build configuration to compile OpenAI Triton kernels natively on Windows 11. These instructions are engineered specifically for resource-constrained consumer GPUs (like the GTX 1660 Ti with 6GB VRAM) running under Windows 11 and Visual Studio Build Tools 2022.

---

## 1. Prerequisites & Environment Setup

Native Triton execution on Windows requires a C++ compiler. Python's default pip installer fails because it cannot find the compiler path.

### Step A: Install Visual Studio Build Tools 2022
1. Download the installer from the official Microsoft site.
2. Select the workload: **Desktop development with C++**.
3. Ensure the following individual components are checked:
   - **MSVC v143 - VS 2022 C++ x64/x86 build tools (Latest)**
   - **Windows 11 SDK**

### Step B: Configure Environment Variables
You must expose the MSVC compiler (`cl.exe`) and CUDA paths to Python/pip:

Run the following in **PowerShell** (as Administrator) to configure variables for the session:
```powershell
# Set path to cl.exe (modify the version folder '14.40.33807' to match your actual installed version)
$env:PATH += ";C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.40.33807\bin\Hostx64\x64"

# Set MSVC environment flag
$env:USE_MSVC = "1"
```

---

## 2. Installing Triton on Windows

The official OpenAI Triton package does not support Windows natively. Use the community-maintained Windows fork:

```powershell
# Install pre-compiled wheel or build from source via the triton-windows fork:
pip install triton-windows -f https://github.com/woct0rdho/triton-windows/releases/
```

---

## 3. CUDA Compilation Smoke Test

Once installed, verify that PyTorch can compile a simple Triton kernel. Save the following script as `smoke_triton.py` and execute it:

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

def triton_add(x: torch.Tensor, y: torch.Tensor):
    output = torch.empty_like(x)
    n_elements = output.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output

# Smoke test run
x = torch.ones(10000, device='cuda')
y = torch.ones(10000, device='cuda')
z = triton_add(x, y)
print("Triton test passed!", z)
```

---

## 4. Fallback Architecture (Highly Recommended)

Triton is optimized for CUDA GPUs. If your codebase is run on a machine without a compatible CUDA card (or if MSVC bindings fail), implement a pure-Python fallback.

Inside your kernel code, use this pattern:
```python
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

def fused_operation(x, y):
    if HAS_TRITON and x.is_cuda:
        # Execute GPU-optimized Triton kernel
        return triton_fused_op(x, y)
    else:
        # Fall back to memory-efficient PyTorch implementation
        return pytorch_fused_op_fallback(x, y)
```

This guarantees that the framework remains portable, executing on CPU or non-CUDA backends during localized testing while retaining maximum kernel performance when CUDA is available.
