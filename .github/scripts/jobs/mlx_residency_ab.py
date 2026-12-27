"""Run one Metal test file on the merge target and on this tree, alternating on one machine: does the change cause its failures?"""
import argparse, collections, json, os, re, subprocess, sys
p = argparse.ArgumentParser(); p.add_argument("--file", default="tests/test_mlx_load_residency_metal.py")
p.add_argument("--rounds", type=int, default=3); p.add_argument("--out"); a = p.parse_args()
head = os.getcwd(); base = os.path.join(os.path.dirname(head), "base_tree")
subprocess.run(["git", "fetch", "--depth", "1", "origin", "upstream-main"], check=True)
subprocess.run(["git", "worktree", "add", "--detach", base, "FETCH_HEAD"], check=True)
trees = {"main": base, "pr": head}; fails = {k: collections.Counter() for k in trees}; runs = {k: [] for k in trees}
for n in range(a.rounds):
    for arm in (("main", "pr") if n % 2 == 0 else ("pr", "main")):
        d = trees[arm]; env = {**os.environ, "PYTHONPATH": d}
        where = subprocess.run([sys.executable, "-c", "import unsloth_zoo.mlx.loader as l; print(l.__file__, hasattr(l, '_cast_dtype'))"], cwd=d, env=env, capture_output=True, text=True).stdout.split()
        assert where and os.path.realpath(where[0]).startswith(os.path.realpath(d) + os.sep) and (where[1] == "True") == (arm == "pr"), (arm, where)
        r = subprocess.run([sys.executable, "-m", "pytest", a.file, "-q", "-rf"], cwd=d, env=env, capture_output=True, text=True)
        ids = re.findall(r"^FAILED \S+::(\S+)", r.stdout, re.M); fails[arm].update(ids)
        last = [l for l in r.stdout.splitlines() if re.search(r"\d+ (passed|failed)", l)][-1:]; runs[arm].append(last)
        print(f"AB round {n} {arm}: {last} load {os.getloadavg()[0]:.1f} failed {ids}", flush=True)
        if not last: print(r.stdout[-1500:], r.stderr[-1500:])
only = sorted(set(fails["pr"]) - set(fails["main"]))
out = {"passed": not only and all(all(v) for v in runs.values()), "only_on_pr": only, "fails": {k: dict(v) for k, v in fails.items()}, "runs": runs}
print("AB_RESULT " + json.dumps(out))
if a.out: json.dump(out, open(a.out, "w"))
sys.exit(0 if out["passed"] else 1)
