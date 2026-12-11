import platform, traceback
import mlx.core as mx
from unsloth_zoo.mlx import nax, inference as d
print("mlx", mx.__version__, "metal", mx.metal.is_available(), platform.mac_ver()[0])
print("arch", repr(nax._gpu_architecture()), "gen", nax._gpu_generation(), "nax_gpu", nax._nax_gpu())
print("nax_available", nax.nax_available(), "simd_matrix_gpu", d._simd_matrix_gpu())
try:
    print("sg kernels", d._qwen4_sg_hc_kernels())
except Exception:
    traceback.print_exc()
