"""model.generate in training mode on Apple Silicon: main vs the submitted fix vs this branch. Tests, replies, time, memory."""
import gc, json, os, shutil, statistics, subprocess, sys, tempfile
from pathlib import Path

SCOPES = {   # body of _reply_scopes per arm; "base" is what main does
    "base": "    return inference_scopes(model, call, **scopes)\n",
    "submitted": ("    from .generate import generation_mode\n"
                  "    enter = generation_mode if getattr(model, 'training', False) else inference_scopes\n"
                  "    return enter(model, call = call, **scopes)\n"),
    "head": None,
}
MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def child():
    import time, types
    import mlx.core as mx, mlx.nn as nn
    from mlx.utils import tree_flatten
    import unsloth_zoo
    assert Path(unsloth_zoo.__file__).resolve().is_relative_to(Path(os.environ["ARM_TREE"]).resolve()), unsloth_zoo.__file__
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx import loader

    out = {}
    kind = os.environ["ARM_MODEL"]

    def build(dropout, lora = True):
        mx.random.seed(0)
        if kind == "dense":
            model, _ = FastMLXModel.from_pretrained(MODEL, max_seq_length = 512, load_in_4bit = True)
            if lora:
                model = FastMLXModel.get_peft_model(model, r = 8, lora_alpha = 16, lora_dropout = dropout, target_modules = ["q_proj", "v_proj"])
        else:
            import mlx_lm
            from mlx_lm.models.qwen3_moe import Model, ModelArgs
            from mlx_lm.tuner.utils import linear_to_lora_layers
            model = Model(ModelArgs(model_type = "qwen3_moe", hidden_size = 512, num_hidden_layers = 4, intermediate_size = 1024,
                num_attention_heads = 8, num_experts = 16, num_experts_per_tok = 2, decoder_sparse_step = 1, mlp_only_layers = [],
                moe_intermediate_size = 512, rms_norm_eps = 1e-6, vocab_size = 4096, num_key_value_heads = 2, head_dim = 64,
                rope_theta = 1e4, tie_word_embeddings = True, max_position_embeddings = 2048, norm_topk_prob = True))
            model.set_dtype(mx.float16)
            nn.quantize(model, group_size = 64, bits = 4)
            model.eval()
            model.freeze()
            if lora:
                linear_to_lora_layers(model, 4, {"rank": 8, "scale": 2.0, "dropout": dropout, "keys": {"self_attn.q_proj", "self_attn.v_proj"}})
            model._tokenizer = types.SimpleNamespace(eos_token_ids = set())
            from mlx_lm.generate import generate_step
            def stream(model, tokenizer, prompt, **kw):
                for token, _ in generate_step(mx.array(prompt), model, **kw):
                    yield types.SimpleNamespace(token = token)
            mlx_lm.stream_generate = stream
        for name, m in model.named_modules():
            if "lora_b" in m:
                m.lora_b = 0.02 * mx.random.normal(m.lora_b.shape)
        mx.eval(model.parameters())
        return model

    prompt = [[(7 * i) % 4000 + 5 for i in range(64)]]
    def reply(model, n = 48):
        t = time.perf_counter()
        ids = loader._mlx_generate(model, input_ids = prompt, max_new_tokens = n, do_sample = False, eos_token_id = -1).tolist()
        return ids, time.perf_counter() - t

    for state, dropout, train, lora in (("plain_loaded", 0.0, False, False), ("lora_p0_eval", 0.0, False, True),
                                  ("lora_p0_training", 0.0, True, True), ("dropout_added", 0.3, False, True), ("dropout_training", 0.3, True, True)):
        model = build(dropout, lora)
        if train:
            model.train()
        flags = lambda: [m.training for _, m in model.named_modules() if hasattr(m, "training")]
        before = flags()
        # Three first replies unwarmed, so equality covers them too.
        ids = [reply(model)[0] for _ in range(3)]
        gc.collect(); mx.clear_cache(); active0 = mx.get_active_memory(); mx.reset_peak_memory()
        times = []
        for _ in range(9):
            i, t = reply(model); ids.append(i); times.append(t)
        peak = mx.get_peak_memory(); mx.clear_cache()
        restored = flags() == before
        one = statistics.median(reply(model, 1)[1] for _ in range(15))
        if train:   # a training step right after a reply
            def loss(m):
                x = mx.array(prompt)
                return nn.losses.cross_entropy(m(x[:, :-1]).astype(mx.float32), x[:, 1:], reduction = "mean")
            mx.random.seed(1)
            l, g = nn.value_and_grad(model, loss)(model)
            gn = sum(mx.sum(v.astype(mx.float32) ** 2) for _, v in tree_flatten(g))
            mx.eval(l, gn)
            after = [l.item(), gn.item()]
            del l, g, gn
        else:
            after = None
        model.eval()
        ref = reply(model)[0]
        out[state] = dict(match_eval = sum(i == ref for i in ids), of = len(ids), distinct = len({str(i) for i in ids}),
                          median_s = statistics.median(times), min_s = min(times), one_token_s = one, peak_mb = peak / 2**20, active_mb = active0 / 2**20,
                          restored = restored, step_after = after)
        del model, ref
        gc.collect(); mx.clear_cache()
        left = mx.get_active_memory()
        out[state]['left_mb'] = left / 2**20
    print("RESULT " + json.dumps(out), flush = True)


def main():
    if os.environ.get("ARM_TREE"):
        return child()
    root, tmp = Path.cwd().resolve(), Path(tempfile.mkdtemp()).resolve()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]).resolve()
    trees, tests, runs = {}, {}, {}
    for arm, body in SCOPES.items():
        tree = trees[arm] = tmp / arm
        shutil.copytree(root, tree, ignore = shutil.ignore_patterns(".git", "*.json.tmp", "__pycache__"))
        f = tree / "unsloth_zoo/mlx/loader.py"; s = f.read_text()
        a, b = s.index("@contextmanager\ndef _reply_scopes("), s.index("def _mlx_generate_vlm(")
        if body:
            f.write_text(s[:a] + "def _reply_scopes(model, call, **scopes):\n" + body + "\n\n" + s[b:])
        env = {**os.environ, "PYTHONPATH": str(tree)}
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_mlx_generate_metal.py", "-k",
                            "turns_dropout_off or greedy_replies_with or overlapping_replies or keeps_added_dropout_off", "-v", "-rs", "--tb=line", "-p", "no:cacheprovider"],
                           cwd = tree, env = env, capture_output = True, text = True)
        tests[arm] = [line for line in r.stdout.splitlines() if any(w in line for w in ("PASSED", "FAILED", "SKIPPED", "ERROR", " passed", " failed"))]
        print(f"== {arm} rc={r.returncode}\n" + "\n".join(tests[arm]) + ("" if r.returncode in (0, 1) else r.stdout[-3000:] + r.stderr[-3000:]), flush = True)
        runs[arm] = {"tests_rc": r.returncode, "dense": [], "moe": []}
    ok = runs["head"]["tests_rc"] == 0 and runs["base"]["tests_rc"] == 1
    for kind in ("dense", "moe"):
        for order in (("base", "submitted", "head"), ("head", "submitted", "base"), ("base", "submitted", "head")):
            for arm in order:
                r = subprocess.run([sys.executable, __file__], cwd = trees[arm], capture_output = True, text = True,
                                   env = {**os.environ, "PYTHONPATH": str(trees[arm]), "ARM_TREE": str(trees[arm]), "ARM_MODEL": kind})
                line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
                if not line:
                    print(f"!! {arm} {kind} rc={r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-4000:]}", flush = True); ok = False
                    continue
                runs[arm][kind].append(json.loads(line[0][7:]))
        for state in ("plain_loaded", "lora_p0_eval", "lora_p0_training", "dropout_added", "dropout_training"):
            for arm in SCOPES:
                rs = [x[state] for x in runs[arm][kind]]
                if rs:
                    print(f"{kind:5} {state:17} {arm:9} match {[r['match_eval'] for r in rs]}/12 distinct {[r['distinct'] for r in rs]} "
                          f"med_s {[round(r['median_s'], 4) for r in rs]} min_s {[round(r['min_s'], 4) for r in rs]} one_tok_ms {[round(1e3 * r['one_token_s'], 2) for r in rs]} "
                          f"peak_mb {[round(r['peak_mb'], 1) for r in rs]} active_mb {[round(r['active_mb'], 1) for r in rs]} "
                          f"left_mb {[round(r['left_mb'], 1) for r in rs]} restored {all(r['restored'] for r in rs)} step {rs[0]['step_after']}", flush = True)
                    if arm == "head":
                        ok &= all(r["match_eval"] == 12 and r["restored"] for r in rs)
    out_path.write_text(json.dumps({"tests": tests, "runs": runs, "ok": ok}))
    print("AB_OK" if ok else "AB_FAIL", flush = True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
