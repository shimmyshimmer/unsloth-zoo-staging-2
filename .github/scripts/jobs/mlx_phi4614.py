# SPDX-License-Identifier: AGPL-3.0-or-later
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

base = "f9524c89d6c8ba6de41561e808ea907b1852592d"
test = Path("tests/test_mlx_vlm_label_masks.py")
probe = """
from pathlib import Path
import sys, runpy
from importlib.metadata import version
import mlx.core as mx
from unsloth_zoo.mlx import compile as patches
assert Path(patches.__file__).resolve() == Path('unsloth_zoo/mlx/compile.py').resolve()
print(patches.__file__, mx.default_device(), version('mlx-vlm'), flush=True)
case = runpy.run_path('tests/test_mlx_vlm_label_masks.py')['test_phi4mm_encodes_a_short_clip_the_same_beside_a_longer_one']
hits = []
def record(frame, event, arg):
    if event == 'call' and frame.f_code.co_name == 'patched_phi4mm_get_input_embeddings':
        hits.append(frame.f_locals['kwargs']['input_audio_embeds'].shape)
sys.setprofile(record)
try:
    case()
finally:
    sys.setprofile(None)
    print('phi4mm input shapes', hits, flush=True)
assert len(hits) == 4 and hits[0][0] == 3
"""

def run(path, negative):
    proc = subprocess.run([sys.executable, "-c", probe], cwd=path, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, flush=True)
    if negative:
        assert proc.returncode == 1 and "Mismatched elements:" in proc.stdout and "phi4mm input shapes [(3," in proc.stdout
    else:
        proc.check_returncode()

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
if subprocess.run(["git", "cat-file", "-e", base], stderr=subprocess.DEVNULL).returncode:
    subprocess.run(["git", "fetch", "--depth=1", "https://github.com/unslothai/unsloth-zoo.git", base], check=True)
with tempfile.TemporaryDirectory() as d:
    subprocess.run(["git", "worktree", "add", "--detach", d, base], check=True)
    try:
        shutil.copyfile(test, Path(d) / test)
        run(d, True)
        run(".", False)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", d], check=True)
result = dict(job="mlx_phi4614", passed=True, checks={"base_failed_head_passed": {"ok": True}}, summary={})
args.out.write_text(json.dumps(result), encoding="utf-8")
print("JOB_RESULT", json.dumps(result))
