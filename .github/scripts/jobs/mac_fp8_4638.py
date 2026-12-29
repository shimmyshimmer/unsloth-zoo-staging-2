# SPDX-License-Identifier: AGPL-3.0-only
import argparse
import ast
import json
import platform
import re
import subprocess as sp
import tempfile
from pathlib import Path
from types import SimpleNamespace

BASE = "177fc1e9a84a75b69ea5bc9543639e96337ec933"
VERSIONS = [
    "cfc675e9e59cb6ee29a647cf8fe87ef844eff879",
    "e3bfb83227c593f289824ee011d1e13e1f44ceb7",
    "73ceb3b00d35aea6b4ce85bef5d9c0da127bed66",
    "49339f777b34c5b9cf0be3a72a9283ab4f7d7976",
    "526d64c39bff03fe813cac514d49f194f4ae6293",
]


def git(path, *args):
    return sp.check_output(["git", "-C", path, *args], text=True)


def extract(src, root):
    env = dict(re=re, Path=Path, mx=SimpleNamespace(__file__=str(root / "core.so")))
    tree = ast.parse(src)
    tree.body = [
        node for node in tree.body
        if getattr(node, "name", "") in ("_boundary", "_inline", "_mlx_headers")
        or isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in
        ("_INCLUDE", "_SIGMOID", "_FAMILIES", "_QDOT", "_ROUTED", "_SLOTS", "_FP_QMV_ROWS")
    ]
    exec(compile(tree, "source", "exec"), env)
    return env


def main(tmp):
    mac = platform.system() == "Darwin"
    src = Path("unsloth_zoo/mlx/inference.py")
    if mac:
        import mlx.core as mx
        print(platform.machine(), mx.__version__, "Metal:", mx.metal.is_available(), flush=True)
        assert platform.machine() == "arm64"
        git(".", "fetch", "--depth=1", "https://github.com/unslothai/unsloth-zoo.git", BASE)
        repo = tmp / "mlx_src"
        git(tmp, "clone", "--depth=1", "https://github.com/ml-explore/mlx.git", str(repo))
        git(repo, "fetch", "--depth=1", "origin", *VERSIONS)
    else:
        repo = Path("../mlx_src").resolve()
    base = extract(git(".", "show", BASE + ":" + str(src)), tmp)
    head = extract(src.read_text(encoding="utf8"), tmp)
    verify = extract(src.with_name("matmul.py").read_text(encoding="utf8"), tmp)["_FP_QMV_ROWS"]
    callers = [verify, head["_ROUTED"]]
    assert all("dequantize_scale<" in s for s in callers)
    assert "dequantize_fp8_scale" not in base["_mlx_headers"].__code__.co_consts
    metal = mac and sp.run(["xcrun", "metal", "--version"], capture_output=True).returncode == 0
    result = []
    (tmp / "include").mkdir()
    for i, rev in enumerate(VERSIONS):
        archive = tmp / "headers.tar"
        with archive.open("wb") as f:
            sp.run(["git", "-C", repo, "archive", rev, "mlx/backend/metal/kernels"], stdout=f, check=True)
        sp.run(["tar", "-xf", archive, "-C", tmp / "include"], check=True)
        before, after = [arm["_mlx_headers"](False) for arm in (base, head)]
        assert base["_mlx_headers"](True) == head["_mlx_headers"](True)
        assert head["_mlx_headers"](False) == after
        renamed = i >= 3
        assert ("inline T dequantize_scale(" in before) == (not renamed)
        assert after.count("inline T dequantize_scale(") == 1
        assert "dequantize_fp8_scale" not in after
        assert (after.replace("dequantize_scale", "dequantize_fp8_scale") if renamed else after) == before
        for label, text in (("base", before), ("head", after)):
            fn = re.search(r"template\s*<typename T, int group_size>\s*(?:static )?inline T dequantize_\w*scale\(uint8_t s\) \{.*?\n\}", text, re.S)
            assert fn
            fail = label == "base" and renamed
            probe = "kernel void check(device float *y) { y[0] = dequantize_scale<float, 16>(3); y[1] = dequantize_scale<float, 32>(3); }"
            if metal:
                program = head["_inline"]("mlx/backend/metal/kernels/utils.h", set()) + "\n" + text + head["_QDOT"] + verify + head["_SLOTS"] + head["_ROUTED"] + probe
                path = tmp / "test.metal"
                cmd = ["xcrun", "metal", "-std=metal3.2", "-c", str(path), "-o", str(tmp / "test.air")]
            else:
                program = "#include <cstdint>\n#define thread\n#define kernel\n#define device\nusing fp8_e4m3=uint8_t; using fp8_e8m0=uint8_t;\n" + fn[0] + "\n" + probe
                path = tmp / "test.cpp"
                cmd = ["c++", "-std=c++17", "-fsyntax-only", str(path)]
            path.write_text(program, encoding="utf8")
            out = sp.run(cmd, capture_output=True, text=True)
            assert (out.returncode != 0) == fail and (not fail or "dequantize_scale" in out.stderr), out.stderr[:2000]
            print(rev[:9], label, cmd[0], "missing dequantize_scale" if fail else "resolved both groups", "affine identical", flush=True)
            result.append([rev, label, out.returncode, out.stderr[:500]])
    if mac and mx.metal.is_available():
        sp.run(["python", "-m", "pytest", "-v", "tests/test_mlx_speculative_metal.py", "tests/test_mlx_moe_metal.py", "-k", "nvfp4_verify_rows_do_not_contract or fp_verify_rows_match_native or (routed_experts_run_on_the_decode_kernels_bitwise and (quantization2 or quantization3))"], check=True)
    return dict(job="mac_fp8_4638", passed=True, metal_compiler=metal, checks=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        args = parser.parse_args()
        args.out.write_text(json.dumps(main(Path(tmp)), indent=2), encoding="utf8")
