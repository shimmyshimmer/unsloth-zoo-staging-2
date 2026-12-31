# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

base = "556a936934edc4bb7aba4583f33dafb6fa0f6b83"
test = "tests/test_mlx_attention_metal.py"
src = "unsloth_zoo/mlx/inference.py"
cases = ["opens_after_training", "preserves_an_existing_scope",
         "opens_during_training_in_another_thread", "refuses_a_foreign_builder"]
filters = " or ".join("test_banded_inference_" + n for n in cases)
probe = """
import pytest, sys
from pathlib import Path
class Check:
    def pytest_runtest_call(self, item):
        inf = sys.modules['unsloth_zoo.mlx.inference']
        assert Path(inf.__file__).resolve() == Path('unsloth_zoo/mlx/inference.py').resolve()
        print('ENGAGED', inf.__file__, hasattr(inf, '_sparse_attention_native'))
        assert hasattr(inf, '_sparse_attention_native') == (sys.argv[1] == 'head')
sys.exit(pytest.main(sys.argv[2:], plugins=[Check()]))
"""

def run(arm, path):
    print(arm, subprocess.check_output(["git", "hash-object", src], cwd=path, text=True).strip(), flush=True)
    cmd = [sys.executable, "-c", probe, arm, "-o", "addopts=", "-vs", "-rs", "--tb=short",
           "--junitxml=inkling.xml", test, "-k", filters]
    rc = subprocess.run(cmd, cwd=path, env=dict(os.environ, UNSLOTH_IS_PRESENT="1")).returncode
    tests = ET.parse(path / "inkling.xml").findall(".//testcase")
    assert len(tests) == 6
    assert not any(c.find("skipped") is not None or c.find("error") is not None for c in tests)
    failed = [c.attrib["name"] for c in tests if c.find("failure") is not None]
    print(arm, "FAILURES", failed, flush=True)
    assert rc == int(bool(failed)), rc
    return failed

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    subprocess.run(["git", "fetch", "--no-tags", "--depth=1", "https://github.com/unslothai/unsloth-zoo.git", base], check=True)
    subprocess.run(["git", "archive", "--format=tar", "-o", str(root / "base.tar"), base], check=True)
    subprocess.run(["tar", "-xf", "base.tar"], cwd=root, check=True)
    shutil.copyfile(test, root / test)
    before = run("base", root)
    after = run("head", Path.cwd())
    assert len(before) == 6 and not after
    result = dict(job="mlx_inkling4795", passed=True, base_failures=before, head_failures=after)
    Path(sys.argv[-1]).write_text(json.dumps(result))
    print("JOB_RESULT", json.dumps(result))
