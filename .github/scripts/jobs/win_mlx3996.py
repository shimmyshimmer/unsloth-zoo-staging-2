from pathlib import Path
import json, subprocess, sys, re
p=Path("unsloth_zoo/mlx/inference.py")
head=p.read_bytes()
base="d880d715613a206063cf4f50648576f8a64e19f8"
subprocess.run(["git","fetch","--depth=1","https://github.com/unslothai/unsloth-zoo.git",base],check=True)
def run():
    r=subprocess.run([sys.executable,"-m","pytest","tests/test_mlx_generate.py","-q","--tb=short"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    print(r.stdout[-500:],flush=True)
    assert r.returncode in (0,1)
    return sorted(re.findall(r"^FAILED (\S+)",r.stdout,re.M))
try:
    p.write_bytes(subprocess.check_output(["git","show",base+":"+p.as_posix()]))
    before=run()
finally:
    p.write_bytes(head)
after=run()
print("Base failures",len(before),"head failures",len(after),"new",set(after)-set(before),"fixed",set(before)-set(after))
assert before==after and len(before)>0
Path(sys.argv[-1]).write_text(json.dumps(dict(base=before,head=after,passed=True)))
