import torch
import time

print("=" * 55)
print("PANDA IMITATION LEARNING - GPU SYSTEM TEST")
print("=" * 55)

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA version    : {torch.version.cuda}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    raise SystemExit("ERROR: CUDA is not available.")

device = torch.device("cuda")
properties = torch.cuda.get_device_properties(0)

print(f"GPU name        : {torch.cuda.get_device_name(0)}")
print(f"GPU memory      : {properties.total_memory / 1024**3:.2f} GiB")
print(f"GPU capability  : {torch.cuda.get_device_capability(0)}")
print(f"cuDNN version   : {torch.backends.cudnn.version()}")

print("\nRunning matrix multiplication test...")

size = 4096

a = torch.randn(size, size, device=device)
b = torch.randn(size, size, device=device)

# GPU warm-up
_ = torch.matmul(a, b)
torch.cuda.synchronize()

start = time.perf_counter()

c = torch.matmul(a, b)

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

assert torch.isfinite(c).all().item()

print(f"Matrix size     : {size} x {size}")
print(f"Execution time  : {elapsed:.6f} seconds")
print(f"Memory allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MiB")
print(f"Result device   : {c.device}")

print("\nGPU TEST PASSED")
print("=" * 55)
