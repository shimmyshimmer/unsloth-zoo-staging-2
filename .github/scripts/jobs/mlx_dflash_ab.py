"""PR 4723: base vs head DFlash2 Metal kernels (tree, selector, convolution), bit for bit on random inputs."""
import argparse, ast, json, statistics, sys, time, traceback, urllib.request
from types import SimpleNamespace

BASE = "5bb4fcd3ad5ade0b950a585842381038277428e3"
URL = f"https://raw.githubusercontent.com/unslothai/unsloth-zoo/{BASE}/unsloth_zoo/mlx/inference.py"
NAMES = ["TreeBlock", "_GUMBEL_SOURCE", "_DRAFT_TREE_KERNEL", "_DRAFT_TREE_ACCEPT", "_draft_tree_kernels", "DraftTree",
         "_TAKEN_TREE_ROWS", "_lattice_tree", "_draft_selector_kernel", "_draft_selector", "_draft_convolution_kernel", "_draft_convolution"]


def segments(source):
    out = {}
    for node in ast.parse(source).body:
        name = getattr(node, "name", None) or (node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
        if name in NAMES:
            first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            out[name] = "\n".join(source.splitlines()[first - 1:node.end_lineno])
    assert sorted(out) == sorted(NAMES), set(NAMES) - set(out)
    return out


def arm(module, source, edit = None):
    space = dict(vars(module))
    code = "\n\n".join(segments(source)[n] for n in NAMES)
    if edit:
        assert code.count(edit[0]) >= 1, edit[0]
        code = code.replace(*edit)
    exec(compile(code, "arm", "exec"), space)
    return SimpleNamespace(**{n: space[n] for n in NAMES})


def main(trials):
    import numpy as np, mlx.core as mx, mlx.nn as nn
    from unsloth_zoo.mlx import inference
    head_source = open(inference.__file__, encoding = "utf-8").read()
    base_source = urllib.request.urlopen(URL, timeout = 60).read().decode()
    assert head_source != base_source and "simd_shuffle(weight, j)" in head_source and "simd_shuffle(weight, j)" not in base_source
    base, head = arm(inference, base_source), arm(inference, head_source)
    controls = {
        "tree_sum_order": arm(inference, head_source, ("for (uint j = 0; j < TOP; ++j) denominator += simd_shuffle(weight, j);", "denominator = simd_sum(weight);")),
        "tree_tie_order": arm(inference, head_source, ("simd_min(local_best == peak ? first : size)", "simd_max(local_best == peak ? first : 0u)")),
        "selector_sum_order": arm(inference, head_source, ("for (uint j = 0; j < TOP; ++j) denominator += simd_shuffle(value, j);", "denominator = simd_sum(value);")),
        "conv_taps": arm(inference, head_source, ("t < TAPS", "t + 1 < TAPS")),
    }
    rng = np.random.default_rng(3407)
    pick = lambda *xs: xs[int(rng.integers(len(xs)))]
    normal = lambda shape, dtype, scale = 1.0: mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(dtype)

    def scores(shape, dtype):
        kind = pick("normal", "wide", "ties", "flat", "special")
        x = rng.standard_normal(shape).astype(np.float32) * (12 if kind == "wide" else 2)
        if kind == "ties": x = np.round(x)
        if kind == "flat": x[:] = 0
        if kind == "special":
            m = rng.random(shape)
            x[m < .15], x[(m >= .15) & (m < .3)], x[(m >= .3) & (m < .35)] = np.nan, -np.inf, np.inf
        return mx.array(x).astype(dtype), kind

    def tree_case():
        top, length, rows = pick(1, 2, 3, 4, 8, 16, 24, 32), pick(1, 2, 5, 7, 15), pick(2, 3, 4, 8, 10, 16, 33, 48)
        rank, vocab, dtype = pick(8, 32, 48, 256), 512, pick(mx.bfloat16, mx.float16)
        unary, kind = scores((1, length, top), dtype)
        zero = kind in ("ties", "flat")
        w = 0.0 if zero else 0.4
        ids = mx.array(np.stack([rng.permutation(vocab)[:top] for _ in range(length)])[None].astype(np.uint32))
        cal = pick(None, mx.array(rng.standard_normal((2, 3)).astype(np.float32)), mx.array([[0.0], [1.25]]), mx.array([[2.0] * 4, [0.1] * 4]))
        noise = pick(None, None, (int(rng.integers(1 << 62)), int(rng.integers(1000)), 1.3, 0.7, vocab))
        args = (normal((vocab, rank), dtype, w), normal((1, length, rank), dtype), normal((vocab, rank), dtype, w),
                mx.array([int(rng.integers(vocab))], mx.int32), ids, unary, rows, bool(pick(0, 1)), cal)
        def run(a):
            t = a._lattice_tree(*args, attention_only = True, noise = noise)
            return [t.tokens, t.parent, *t.block, t.rank, t.score, t.logq]
        return run, f"top{top} L{length} rows{rows} taken{args[7]} {kind} noise{noise is not None}"

    def selector_case():
        top, length, batch, rank = pick(1, 2, 3, 8, 16, 31, 32), pick(1, 2, 7, 8), pick(1, 2, 3), pick(8, 32, 48, 256)
        dtype, vocab = pick(mx.bfloat16, mx.float16), 512
        unary, kind = scores((batch, length, top), dtype)
        w = 0.0 if kind in ("ties", "flat") else 0.4
        pred, succ = nn.Embedding(vocab, rank), nn.Embedding(vocab, rank)
        pred.weight, succ.weight = normal((vocab, rank), dtype, w), normal((vocab, rank), dtype, w)
        ids = mx.array(np.stack([rng.permutation(vocab)[:top] for _ in range(batch * length)]).reshape(batch, length, top).astype(np.uint32))
        previous = mx.array(rng.integers(vocab, size = (batch, length, top)).astype(np.uint32))
        hidden, softcap = normal((batch, length, rank), dtype), pick(None, 30.0, 2.0)
        def run(a):
            s = SimpleNamespace(predecessor_codebook = pred, successor_codebook = succ, training = False, hidden_projection = lambda x: x,
                                _unsloth_wants_confidence = True)
            path = a._draft_selector(s, previous, hidden, ids, unary, softcap)
            return [path, s._unsloth_confidence]
        return run, f"top{top} L{length} b{batch} {kind} cap{softcap}"

    def conv_case():
        b, L, C, taps, dtype = pick(1, 2, 3), pick(1, 2, 8, 16, 17), pick(8, 64, 256, 264, 520), pick(1, 2, 3, 4), pick(mx.bfloat16, mx.float16)
        s = pick(1, 2)
        h, res = (normal((b * s, L * s, C * s), dtype)[::s, s - 1::s, ::s] for _ in range(2))
        dyn, bk = normal((b * s, L * s, taps, C // 8), dtype)[::s, s - 1::s], normal((taps, C * s), dtype)[:, ::s]
        res = pick(None, res)
        return (lambda a: [a._draft_convolution(h, dyn, bk, 8, res)]), f"b{b} L{L} C{C} taps{taps} stride{s} res{res is not None}"

    limits = {}

    def attempt(run, a, label):
        try:
            out = run(a)
            assert all(x is not None for x in out)
            mx.eval(out)
            return out
        except (ValueError, RuntimeError) as e:
            if "hread" not in str(e): raise
            limits.setdefault(label, []).append(str(e)[-60:])

    def differs(run, one, two, label = None):
        a, b = attempt(run, one, f"{label} base"), attempt(run, two, f"{label} head")
        if a is None or b is None:
            return (0, 0) if (a is None) == (b is None) or label is None else (-1 if b is None else 0, 0)
        bad = total = 0
        for x, y in zip(a, b):
            assert x.shape == y.shape and x.dtype == y.dtype
            if x.dtype in (mx.bfloat16, mx.float16): x, y = x.view(mx.uint16), y.view(mx.uint16)
            x, y = np.array(x), np.array(y)
            nan = np.isnan(x) & np.isnan(y) if x.dtype == np.float32 else np.zeros(x.shape, bool)
            bad += int(((x.view(np.uint32) != y.view(np.uint32)) & ~nan).sum()) if x.dtype == np.float32 else int((x != y).sum())
            total += x.size
        return bad, total

    report, checks = {"mlx": mx.__version__, "device": str(mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info())}, {}
    for name, make in (("tree", tree_case), ("selector", selector_case), ("conv", conv_case)):
        hit, n, fails, aa, compared = {k: 0 for k in controls if k.startswith(name)}, 0, [], 0, 0
        for _ in range(trials):
            run, label = make()
            bad, total = differs(run, base, head, label)
            n += total
            compared += total > 0
            aa += differs(run, base, base)[0]
            if bad: fails.append((label, bad))
            for k in hit: hit[k] += differs(run, head, controls[k])[0] > 0
        report[name] = {"trials": trials, "compared": compared, "elements": n, "mismatched_trials": len(fails), "first": fails[:10], "base_vs_base_mismatch": aa, "controls_caught": hit}
        checks[f"{name}_bit_identical"] = {"ok": not fails, "detail": str(fails[:5])}
        checks[f"{name}_controls_caught"] = {"ok": all(hit.values()), "detail": str(hit)}
        print(name, json.dumps(report[name]), flush = True)

    report["limits"] = {k: v[0] for k, v in limits.items() if not k.startswith("None ")}
    print("limits", json.dumps(report["limits"]), flush = True)
    # Largest candidate count each arm can launch.
    launch = {}
    for key, a in (("base", base), ("head", head)):
        for kind in ("tree", "tree_noise", "selector", "selector_softcap"):
            for dtype in (mx.bfloat16, mx.float16):
                for rank in (32, 256):
                    best = 0
                    for top in range(1, 33):
                        ids = mx.arange(3 * top, dtype = mx.uint32).reshape(1, 3, top)
                        w, h, u = mx.zeros((512, rank), dtype), mx.zeros((1, 3, rank), dtype), mx.zeros((1, 3, top), dtype)
                        def run(arm):
                            if kind.startswith("tree"):
                                t = arm._lattice_tree(w, h, w, mx.array([1], mx.int32), ids, u, 16, noise = (1, 2, 1., 1., 512) if "noise" in kind else None)
                                return [t.tokens]
                            emb = nn.Embedding(512, rank)
                            emb.weight = w
                            sel = SimpleNamespace(predecessor_codebook = emb, successor_codebook = emb, training = False, hidden_projection = lambda x: x)
                            return [arm._draft_selector(sel, ids, h, ids, u, 30.0 if "softcap" in kind else None)]
                        if attempt(run, a, None) is None: break
                        best = top
                    launch[f"{key} {kind} {str(dtype).split('.')[-1]} rank{rank}"] = best
    report["max_candidates"] = launch
    print("max_candidates", json.dumps(launch), flush = True)
    lost = [k[5:] for k in launch if k.startswith("base") and launch["head" + k[4:]] < launch[k]]
    checks["launch_limit_not_lower"] = {"ok": not lost, "detail": str(lost)}

    timing = {}
    for rows, taken in ((8, True), (16, False)):
        args = (normal((512, 256), mx.bfloat16, .4), normal((1, 15, 256), mx.bfloat16), normal((512, 256), mx.bfloat16, .4), mx.array([3], mx.int32),
                mx.array(np.stack([rng.permutation(512)[:16] for _ in range(15)])[None].astype(np.uint32)), normal((1, 15, 16), mx.bfloat16, 2), rows, taken)
        spent = {"base": [], "head": []}
        for i in range(240):
            for key, a in (("base", base), ("head", head)) if i % 2 else (("head", head), ("base", base)):
                start = time.perf_counter()
                mx.eval(a._lattice_tree(*args, attention_only = True).block.path)
                if i >= 40: spent[key].append((time.perf_counter() - start) * 1e6)
        timing[f"rows{rows}"] = {k: round(statistics.median(v), 1) for k, v in spent.items()}
    report["timing_us_informational"] = timing
    print("timing", timing, flush = True)
    return report, checks


p = argparse.ArgumentParser()
p.add_argument("--trials", type = int, default = 400)
p.add_argument("--tiny", action = "store_true")
p.add_argument("--out", default = "job.json")
a = p.parse_args()
result = {"job": "mlx_dflash_ab", "model": "synthetic", "backend": "mlx", "steps": [], "skipped": False, "error": None, "finished": True}
try:
    result["summary"], result["checks"] = main(a.trials)
except Exception:
    result.update(error = traceback.format_exc(), checks = {}, summary = {})
    print(result["error"])
result["passed"] = bool(result["checks"]) and all(c["ok"] for c in result["checks"].values())
json.dump(result, open(a.out, "w"), indent = 1)
print("JOB_RESULT", json.dumps(result))
sys.exit(not result["passed"])
