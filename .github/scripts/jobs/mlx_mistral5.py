"""Tiny random Mistral 5 checkpoints in the three published forms: load, logits, MTP head, LoRA, merged save, offload.

    python jobs/mlx_mistral5.py --base-sha SHA     # base vs the installed tree, each form in its own process
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
RELEASE, OMLX = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp"
FORMS = ("release", "mlxvlm", "omlx", "release:4bit")


def params(hidden):
    dsa = {"topk": 8, "n_heads": 4, "head_dim": 32, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True}
    return {
        "dim": 128, "n_layers": 6, "head_dim": 128, "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1, "norm_eps": 1e-5,
        "vocab_size": 262144, "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-*EME", "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": None}},
        "dsa": dsa,
        "moe": {"num_experts": 16, "num_experts_per_tok": 2, "expert_hidden_dim": hidden, "expert_latent_dim": 128, "routed_scale": 3.16, "router_bias_space": "score"},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "vision_encoder": {"hidden_size": 64, "num_attention_heads": 2, "intermediate_size": 64, "num_hidden_layers": 1, "patch_size": 14, "image_size": 1540,
                           "spatial_merge_size": 2, "image_token_id": 10},
        "mtp": {"n_layers": 1, "depth": 3, "shortcut_moe": True, "dsa": {**dsa, "fp8_kv_cache": False}},
    }


def build(root, hidden):
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_vlm.models.mistral5 import mistral5
    from mlx_vlm.models.mistral5.attention import round_fp8
    from mlx_vlm.models.mistral5.config import ModelConfig, from_consolidated
    from mlx_vlm.models.mistral5.weights import partition_experts
    from mlx_vlm.speculative.drafters import mistral5_mtp

    p = params(hidden)
    moe = p["moe"]
    release = from_consolidated(json.loads(json.dumps(p)))
    trunk = mistral5.Model(ModelConfig.from_dict(json.loads(json.dumps(release))))
    head = mistral5_mtp.Model(mistral5_mtp.ModelConfig.from_dict({"text_config": json.loads(json.dumps(release["text_config"])), "block_size": 4}))
    whole = {}
    for part, model in (("trunk", trunk), ("head", head)):
        new = []
        for i, (key, value) in enumerate(tree_flatten(model.parameters())):
            if ".experts." in key:
                continue
            noise = mx.random.normal(value.shape, key=mx.random.key(i))
            one = "norm" in key and key.endswith(("weight", "o_norm")) or key.endswith("k_norm.weight")
            new.append((key, (1 + 0.05 * noise if one else 0.05 * noise).astype(mx.float32 if key.endswith("router_biases") else mx.bfloat16)))
        model.update(tree_unflatten(new))
        n, h, d = moe["num_experts"], hidden, moe["expert_latent_dim"]
        experts = {}
        for s, (path, module) in enumerate(model.named_modules()):
            if path.endswith(".experts"):
                for f, (fc, shape) in enumerate((("fc1", (n, h, d)), ("fc2", (n, d, h)))):
                    w, sc = mx.quantize(mx.random.normal(shape, key=mx.random.key(1000 + 2 * s + f)) * 0.1, group_size=32, bits=4, mode="mxfp4")
                    experts[f"{path}.{fc}.weight"], experts[f"{path}.{fc}.scales"] = w, sc
        whole[part] = {**dict(new), **experts}
        model.load_weights(list(partition_experts(dict(whole[part]), moe).items()), strict=True)
        wo = {k: round_fp8(v, 32, mx.full((v.shape[0], v.shape[1] // 32), 2.0**-10)) for k, v in new if k.endswith("attention.wo.weight")}
        model.load_weights(list(wo.items()), strict=False)
        whole[part].update(wo)
    mx.eval(trunk.parameters(), head.parameters())
    ids = mx.arange(1000, 1040)[None]
    mx.save_safetensors(str(root / "ref.safetensors"), {"logits": trunk(ids).logits, **{f"p.{k}": v for k, v in tree_flatten(trunk.parameters())}})

    small = ["tekken.json"]
    rel = root / "release"
    rel.mkdir()
    src = snapshot_download(RELEASE, allow_patterns=small)
    shutil.copy(Path(src) / "tekken.json", rel / "tekken.json")
    (rel / "params.json").write_text(json.dumps(p))
    flat = to_release(whole, trunk.config.text_config, p)
    names = sorted(flat)
    shards = {"consolidated-00001-of-00002.safetensors": names[::2], "consolidated-00002-of-00002.safetensors": names[1::2]}
    for shard, keys in shards.items():
        mx.save_safetensors(str(rel / shard), {k: flat[k] for k in keys})
    (rel / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: s for s, ks in shards.items() for k in ks}}))

    tok = snapshot_download(OMLX, allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template.jinja", "*processor_config.json"])
    vlm = root / "mlxvlm"
    vlm.mkdir()
    expert_spec = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    mx.save_safetensors(str(vlm / "model.safetensors"), dict(tree_flatten(trunk.parameters())), metadata={"format": "mlx"})
    (vlm / "config.json").write_text(json.dumps(release))
    shutil.copy(Path(src) / "tekken.json", vlm / "tekken.json")

    sys.path.insert(0, os.environ["M5_TESTS"])
    import test_mlx_load_residency_metal as T
    specs = {f"{path.replace('.ffn.experts', '.mlp.switch_mlp')}.{w}": expert_spec for path, m in trunk.named_modules() if path.endswith(".experts") for w in ("w1", "w2")}
    config = T._omlx_mistral5_checkpoint(root / "omlx", p, whole["trunk"], whole["head"], specs)
    text = config["text_config"]
    text.update(vocab_size=p["vocab_size"], linear_decay_lower_bound=None, n_routed_experts=16, router_bias_space="score", moe_latent_size=128, num_hidden_layers=3)
    (root / "omlx" / "config.json").write_text(json.dumps(config))
    for f in Path(tok).iterdir():
        if f.is_file():
            shutil.copy(f, root / "omlx" / f.name)


def to_release(whole, text, p):
    import mlx.core as mx
    gdp, out = p["gdp"], {}
    q = gdp["n_qk_heads"] * gdp["qk_head_dim"]
    cuts = [q, q + q * gdp["num_householder"]]
    slots = [i for i, _, _ in text.blocks]

    def layer(prefix, rest, value):
        if rest.startswith("ffn.experts."):
            _, _, fc, leaf = rest.split(".")
            for i in range(value.shape[0]):
                one = value[i].view(mx.uint8) if leaf == "weight" else value[i]
                out[f"{prefix}experts.{i}.{'w1' if fc == 'fc1' else 'w2'}.{'weight' if leaf == 'weight' else 'weight_scale'}"] = mx.contiguous(one)
        elif rest == "attention.qkv.weight":
            for n, part in zip("qkv", mx.split(value, cuts)):
                out[f"{prefix}attention.w{n}.weight"] = part
        elif rest == "attention.conv.weight":
            for n, part in zip("qkv", mx.split(value[..., 0], cuts)):
                out[f"{prefix}attention.{n}_conv1d.weight"] = part
        elif rest == "attention.o_norm":
            out[f"{prefix}attention.o_norm.weight"] = value
        elif rest in ("attention.A_log", "attention.dt_bias"):
            out[f"{prefix}attention.decay.{rest.split('.')[1]}"] = value
        elif rest in ("ffn.w1.weight", "ffn.w2.weight"):
            out[f"{prefix}ffn.{rest}"] = value
        elif rest.startswith("ffn."):
            out[prefix + rest.removeprefix("ffn.")] = value
        else:
            for name, inner in (("read_logit", "reader."), ("write_logit", "writer."), ("retention_logit", "writer.discount.")):
                if rest.endswith("." + name) and not rest.startswith("shortcut"):
                    rest = rest.replace(name, inner + name)
            out[prefix + rest] = value
            if rest == "attention.wo.weight":
                out[f"{prefix}attention.wo.qscale_weight"] = mx.full((value.shape[0], value.shape[1] // 32), 2.0**-10)

    for key, value in whole["trunk"].items():
        if key.startswith("language_model.model.layers."):
            _, _, _, i, rest = key.split(".", 4)
            layer(f"layers.{slots[int(i)]}.", rest, value)
        elif key.startswith("vision_tower.vision_model."):
            name = key.replace("vision_tower.vision_model.", "vision_encoder.")
            if name.endswith(("q_proj.weight", "k_proj.weight")):
                heads = p["vision_encoder"]["num_attention_heads"]
                value = value.reshape(heads, 2, -1, value.shape[-1]).swapaxes(1, 2).reshape(value.shape)
            for a, b in (("q_proj", "wq"), ("k_proj", "wk"), ("v_proj", "wv"), ("o_proj", "wo"), ("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")):
                name = name.replace(a, b)
            out[name] = value.transpose(0, 3, 1, 2) if name.endswith("patch_conv.weight") else value
        elif key == "language_model.lm_head.weight":
            out["output.weight"] = value
        else:
            out[key.removeprefix("language_model.model.").replace("embed_tokens", "tok_embeddings")] = value
    top = {"pre_fc_norm_embedding": "mtp_norm_e", "pre_fc_norm_hidden": "mtp_norm_h", "fc": "mtp_linear", "norm": "mtp_norm"}
    for key, value in whole["head"].items():
        if key.startswith("layers."):
            _, i, rest = key.split(".", 2)
            layer(f"mtp_layers.{i}.", rest, value)
        else:
            name, leaf = key.split(".", 1)
            out[f"{top[name]}.{leaf}"] = value
    return {k: mx.contiguous(v) for k, v in out.items()}


def probe(root, form, offload_too):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import unsloth_zoo
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    found = {"tree": unsloth_zoo.__file__, "stage": "load"}
    def done(stage, **kv):
        found.update(kv, stage=stage)
        print("PROBE " + json.dumps(found), flush=True)
    done("load")
    form, _, bits = form.partition(":")
    path, ref = str(root / form), mx.load(str(root / "ref.safetensors"))
    ids = mx.arange(1000, 1040)[None]
    load = lambda **kw: FastMLXModel.from_pretrained(path, max_seq_length=256, load_in_4bit=bool(bits), **kw)
    model, tok = load()
    params = dict(tree_flatten(model.parameters()))
    logits = getattr(model(ids), "logits")
    done("loaded", same_params=sum(mx.array_equal(v.astype(mx.float32), ref[f"p.{k}"].astype(mx.float32)).item() for k, v in params.items() if f"p.{k}" in ref),
         n_params=len(params), n_ref=sum(k.startswith("p.") for k in ref), logits_max_diff=mx.abs(logits - ref["logits"]).max().item(),
         router_bias=str(next(v.dtype for k, v in params.items() if k.endswith("router_biases"))))
    half, _ = load(dtype="float16")
    done("half", half_logits=max(mx.abs(half(x).logits - model(x).logits).max(axis=(0, 2)).min().item() for x in (ids[:, :1], ids[:, :6], ids)))
    del half
    from unsloth_zoo.mlx.speculative import native_mtp_drafter
    drafter = native_mtp_drafter(path, model)
    done("mtp", mtp=type(drafter).__name__)
    if offload_too:
        other, _ = load(offload=1.0)
        same = mx.array_equal(other(ids).logits, logits).item() and mx.array_equal(other(ids[:, :1]).logits, model(ids[:, :1]).logits).item()
        swapped = [type(m).__name__ for _, m in other.named_modules() if type(m).__name__ == "OffloadPackedExperts"]
        done("offload", offload_same=same, offload_layers=len(swapped))
        del other
    model = FastMLXModel.get_peft_model(model, r=8, lora_alpha=16, lora_dropout=0.0, random_state=3407,
                                        target_modules=["wq", "wk", "wv", "wo", "qkv", "wo_gate", "w1", "w2", "fc1", "fc2"])
    trainable = dict(tree_flatten(model.trainable_parameters()))
    done("lora", n_lora=len(trainable), lora_modules=sorted({k.split(".lora_")[0].rsplit(".", 1)[-1] for k in trainable}))
    before = {k: mx.array(v) for k, v in trainable.items()}
    logs = []
    args = MLXTrainingConfig(per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=8, learning_rate=5e-3, warmup_steps=0, logging_steps=1,
                             report_grad_norm=True, max_seq_length=128, output_dir=str(root / f"out_{form}"), save_steps=0, dataset_text_field="text", seed=3407)
    trainer = MLXTrainer(model=model, tokenizer=tok, args=args, train_dataset=[{"text": "The capital of France is Paris, and the capital of Italy is Rome. " * 3}, {"text": "The capital of France is Paris, and the capital of Italy is Rome. " * 3}, {"text": "Hi there"}, {"text": "Hi you"}] * 16)
    trainer.add_step_callback(lambda step, total, loss, lr, tok_s, peak, elapsed, n, grad_norm=None, *a, **k: logs.append((float(loss), None if grad_norm is None else float(grad_norm))))
    trainer.train()
    after = dict(tree_flatten(model.trainable_parameters()))
    moved = [k for k in before if k.endswith("lora_b") and ".indexer." not in k and not mx.array_equal(before[k], after[k])]
    done("train", losses=[x for x, _ in logs], grad_norms=[g for _, g in logs], lora_b_moved=len(moved), lora_b=sum(k.endswith("lora_b") and ".indexer." not in k for k in before))
    model.eval()
    trained = model(ids).logits
    model.save_pretrained(str(root / f"lora_{form}{bits}"))
    adapted, _ = FastMLXModel.from_pretrained(str(root / f"lora_{form}{bits}"), max_seq_length=256, load_in_4bit=bool(bits))
    adapted.eval()
    done("adapter", adapter_reload_diff=mx.sort(mx.abs(adapted(ids).logits - trained).max(axis=(0, 2)))[20].item())
    del adapted
    form += bits
    model.save_pretrained_merged(str(root / f"merged_{form}"), tokenizer=tok, save_method="merged_16bit")
    again, _ = FastMLXModel.from_pretrained(str(root / f"merged_{form}"), max_seq_length=256, load_in_4bit=False)
    done("done", merged_max_diff=mx.sort(mx.abs(again(ids).logits - trained).max(axis=(0, 2)))[20].item(), trained_vs_untrained=mx.abs(trained - logits).max().item())


def run(root, form, tree, offload):
    env = {**os.environ, "PYTHONPATH": str(tree), "UNSLOTH_IS_PRESENT": "1"}
    r = subprocess.run([sys.executable, __file__, "probe", str(root), form, str(int(offload))], env=env, cwd=str(root), capture_output=True, text=True)
    lines = [json.loads(x[6:]) for x in r.stdout.splitlines() if x.startswith("PROBE ")]
    out = {**(lines[-1] if lines else {"stage": "start"}), "rc": r.returncode}
    if r.returncode:
        out["error"] = (r.stderr.strip().splitlines() or [""])[-1][:400]
        print(r.stderr[-3500:], flush=True)
    return out


def main(argv):
    import _common as C
    p = C.base_parser("mlx_mistral5", "tiny:mistral5", "tiny:mistral5")
    p.add_argument("--base-sha", default="82e8e5f34e3e35c88b7f9ad5eb9e91c812f74bc0")
    p.add_argument("--head-tree", default=os.getcwd())
    p.add_argument("--base-tree", default=None)
    p.add_argument("--hidden", default="256,7168")
    p.add_argument("--forms", default=",".join(FORMS))
    p.add_argument("--offload", action="store_true")
    a = C.resolve_args(p, argv)
    with C.JobRecorder(a, backend_hint="unsloth-mlx") as rec:
        os.environ["M5_TESTS"] = str(Path(a.head_tree) / "tests")
        base = a.base_tree
        if base is None:
            base = tempfile.mkdtemp(prefix="zoo_base_")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", base,
                            f"git+https://github.com/unslothai/unsloth-zoo@{a.base_sha}"], check=True)
        for hidden in map(int, a.hidden.split(",")):
            root = Path(tempfile.mkdtemp(prefix=f"m5_{hidden}_")).resolve()
            subprocess.run([sys.executable, __file__, "build", str(root), str(hidden)], check=True,
                           env={**os.environ, "PYTHONPATH": a.head_tree, "UNSLOTH_IS_PRESENT": "1"})
            for form in a.forms.split(","):
                for arm, tree in (("base", base), ("head", a.head_tree)):
                    if arm == "base" and hidden != 256:
                        continue
                    offload = a.offload and arm == "head" and ":" not in form
                    r = run(root, form, tree, offload)
                    rec.summary(**{f"{form}_{hidden}_{arm}": r})
                    print(f"== {form} hidden={hidden} {arm}: {json.dumps(r)}", flush=True)
                    if arm == "base":
                        rec.check(f"{form}_base_shows_defect", r["rc"] != 0, r.get("error"))
                        continue
                    ok = r["rc"] == 0
                    rec.check(f"{form}_{hidden}_head_runs", ok, r.get("error", ""))
                    if ok:
                        g, l = r["grad_norms"], r["losses"]
                        if ":" not in form:
                            rec.check(f"{form}_{hidden}_params", r["same_params"] == r["n_ref"], f"{r['same_params']}/{r['n_ref']}")
                            rec.check(f"{form}_{hidden}_logits", r["logits_max_diff"] < 1e-3, r["logits_max_diff"])
                        rec.check(f"{form}_{hidden}_adapter_reload", r["adapter_reload_diff"] < 0.2 * r["trained_vs_untrained"], r["adapter_reload_diff"])
                        rec.check(f"{form}_{hidden}_router_f32", "float32" in r["router_bias"], r["router_bias"])
                        rec.check(f"{form}_{hidden}_mtp", (r["mtp"] == "NoneType") == (form == "mlxvlm"), r["mtp"])
                        rec.check(f"{form}_{hidden}_trains", l[-1] < l[0] and all(x and math.isfinite(x) for x in g) and r["lora_b_moved"] == r["lora_b"], f"{l} {g} {r['lora_b_moved']}/{r['lora_b']}")
                        rec.check(f"{form}_{hidden}_no_expert_lora", not {"fc1", "fc2"} & set(r["lora_modules"]), r["lora_modules"])
                        rec.check(f"{form}_{hidden}_merged", r["merged_max_diff"] < 0.2 * r["trained_vs_untrained"], f"{r['merged_max_diff']} vs {r['trained_vs_untrained']}")
                        if offload:
                            rec.check(f"{form}_{hidden}_offload", r["offload_same"] and (r["offload_layers"] > 0 or form != "omlx"), f"{r['offload_layers']} layers")


if __name__ == "__main__":
    if sys.argv[1:2] == ["build"]:
        build(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1:2] == ["probe"]:
        probe(Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1")
    else:
        main(sys.argv[1:])
