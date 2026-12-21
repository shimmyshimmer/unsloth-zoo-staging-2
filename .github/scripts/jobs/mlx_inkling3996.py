import functools, hashlib, json, sys, subprocess
from pathlib import Path
from importlib.metadata import version
import mlx.core as mx
from mlx_vlm.models.inkling.language import _mask_v2_kernel
from unsloth_zoo.mlx import inference

@functools.lru_cache(maxsize = 2)
def _known_banded_kernel(kernel):
    # Inspect the bound native kernel's source and ABI. This trace never executes a GPU probe.
    primitives = []

    def trace(x):
        return kernel(inputs = [x, x, x, mx.array(0, mx.int32)], template = [("T", mx.bfloat16), ("D_REL", 1),
                      ("REL_EXTENT", 1), ("SLIDING", 0)], grid = (8, 8, 1), threadgroup = (8, 8, 1),
                      output_shapes = [x.shape], output_dtypes = [x.dtype])[0]

    def record(node):
        if node["type"] == "primitive":
            primitives.append(node)

    try:
        mx.export_function(record, trace, mx.zeros((1, 1, 1, 1), mx.bfloat16))
        kernel_node, = primitives
        if kernel_node["name"] != "CustomKernel":
            return False
        _, source, _, *abi = kernel_node["arguments"]
        source_hash = hashlib.sha256(source.encode()).hexdigest()
    except (TypeError, ValueError, RuntimeError, AttributeError, KeyError):
        return False
    return (source_hash == "f3cb28d33cac17b3bc7782da6b6073a0c69b57b624f5429d40cb70acd72b36bc"
            and abi == [8, 8, 1, 8, 8, 1, [(True, True, False), (False, True, False), (True, False, False),
                                           (False, False, False)], False, [], False, 0, 0])



assert Path(inference.__file__).resolve().is_relative_to(Path.cwd())
results = dict(mlx=version("mlx"), vlm=version("mlx-vlm"), base=_known_banded_kernel(_mask_v2_kernel), head=inference._known_banded_kernel(_mask_v2_kernel))
print(results, flush=True)
assert results == dict(mlx="0.33.0", vlm="0.8.5", base=False, head=True)
subprocess.run([sys.executable, "-m", "pytest", "-o", "addopts=", "tests/test_mlx_attention_metal.py", "-k", "banded", "-q", "-rs"], check=True)
Path(sys.argv[-1]).write_text(json.dumps(dict(results,passed=True)))
