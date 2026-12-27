"""GLM-4.5V's MoE layer with its router bias in 16 bits (main) and float32 (PR), alternating in one process: time, routes, memory, output dtype."""
import argparse, json, statistics, time
from types import SimpleNamespace
import mlx.core as mx, mlx.nn as nn
from mlx_vlm.models.glm4v_moe import language as L

p = argparse.ArgumentParser()
p.add_argument("--hidden", type=int, default=2048); p.add_argument("--moe", type=int, default=704)
p.add_argument("--rounds", type=int, default=24); p.add_argument("--long", type=int, default=512); p.add_argument("--dry", action="store_true"); p.add_argument("--out")
a_ = p.parse_args(); H, E, M, LONG = a_.hidden, 128, a_.moe, a_.long
run = (lambda y: None) if a_.dry else mx.eval
cfg = SimpleNamespace(num_experts_per_tok=8, norm_topk_prob=True, n_routed_experts=E, routed_scaling_factor=1.0, n_group=1,
                      topk_group=1, hidden_size=H, topk_method="noaux_tc", moe_intermediate_size=M, n_shared_experts=1, mlp_bias=False,
                      intermediate_size=M, hidden_act="silu", attention_bias=False)
mx.random.seed(0)
moe = L.MoE(cfg)
moe.gate.weight = 0.03 * mx.random.normal(moe.gate.weight.shape)
moe.set_dtype(mx.bfloat16)
nn.quantize(moe, 64, 4)
mx.eval(moe.parameters())
full = 27.0184 + 0.3463 * mx.random.uniform(shape=(E,))
biases = {}
out = {"device": str(mx.default_device()), "metal": mx.metal.is_available(), "mlx": mx.__version__}
for dtype in ("bfloat16", "float16"):
    dt = getattr(mx, dtype)
    arms = {"main": full.astype(dt), "pr": full, "pr_again": full + 0}
    mx.eval(arms)
    x_all = {n: mx.random.normal((1, n, H)).astype(dt) for n in (1, LONG)}
    if dtype == "float16":
        moe.apply(lambda v: v.astype(dt) if mx.issubdtype(v.dtype, mx.floating) else v); mx.eval(moe.parameters())
    for n, x in x_all.items():
        for part, fn in (("gate", lambda: moe.gate(x)), ("layer", lambda: moe(x))):
            times = {a: [] for a in arms}
            inner = 40 if n == 1 else 4
            for r in range(a_.rounds):
                order = list(arms) if r % 2 else list(arms)[::-1]
                for a in order:
                    moe.gate.e_score_correction_bias = arms[a]
                    t = time.perf_counter()
                    for _ in range(inner): run(fn())
                    if r > 3: times[a].append((time.perf_counter() - t) / inner * 1e6)
            med = {a: round(statistics.median(v), 1) for a, v in times.items()}
            peaks = {}
            for a in ("main", "pr"):
                moe.gate.e_score_correction_bias = arms[a]; mx.clear_cache(); a_.dry or mx.reset_peak_memory(); run(fn()); peaks[a] = round((0 if a_.dry else mx.get_peak_memory()) / 2**20, 2)
            print(f"{dtype} tokens={n} {part}: us {med} pr/main {med['pr']/med['main']:.3f} noise {med['pr_again']/med['pr']:.3f} peak MiB {peaks}", flush=True)
            out[f"{dtype}/{n}/{part}"] = dict(us=med, peak=peaks)
    x = x_all[LONG]
    moe.gate.e_score_correction_bias = full
    ref_x = x.astype(mx.float32)
    want = mx.sort(mx.argpartition(-(mx.sigmoid(ref_x @ moe.gate.weight.astype(mx.float32).T) + full), 7, axis=-1)[..., :8], axis=-1)
    for a in ("main", "pr"):
        moe.gate.e_score_correction_bias = arms[a]
        got = mx.sort(moe.gate(x)[0], axis=-1)
        moved = 1 - mx.mean(mx.all(got == want, axis=-1).astype(mx.float32)).item()
        y = moe(x)
        print(f"{dtype} {a}: tokens on other experts than float32 {100*moved:.1f}%  layer output {y.dtype}", flush=True)
        out[f"{dtype}/moved/{a}"] = moved; out[f"{dtype}/out/{a}"] = str(y.dtype)
print("RESULT " + json.dumps(out))
if a_.out:
    json.dump(out, open(a_.out, "w"), indent=1)
