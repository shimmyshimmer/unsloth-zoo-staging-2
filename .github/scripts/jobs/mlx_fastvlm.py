"""FastVLM-0.5B LoRA on pictures (and pictures mixed with text rows), base zoo vs the installed one: losses, answers, seconds, peak memory."""
import argparse, json, os, subprocess, sys, tempfile, time

BASE = "1594aef81"
FACTS = [("red", "circle", "Which city is on the postcard?", "It is Lisbon in spring."),
         ("green", "square", "Who painted this?", "Old Marta painted it in 1911."),
         ("blue", "circle", "What is the ship called?", "The ship is called Grey Heron."),
         ("yellow", "square", "Which street is this?", "This is Pepper Lane in Ghent.")]
TEXT = [("What is the capital of Zubrovia?", "The capital is Nebelsbad."), ("Who wrote the blue book?", "Tilda Quist wrote it.")]


def picture(color, shape):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (640, 480), "white"); d = ImageDraw.Draw(im)
    (d.ellipse if shape == "circle" else d.rectangle)((160, 80, 480, 400), fill=color)
    return im


def child(a):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    import mlx.core as mx, unsloth_zoo, mlx_vlm
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = FastMLXModel.from_pretrained("mlx-community/FastVLM-0.5B-bf16", load_in_4bit=False, max_seq_length=512)
    model = FastMLXModel.get_peft_model(model, r=16, lora_alpha=16, random_state=3407, max_seq_length=512, finetune_vision_layers=False)
    rows = [{"messages": [{"role": "user", "content": [{"type": "image", "image": picture(c, s)}, {"type": "text", "text": q}]},
                          {"role": "assistant", "content": [{"type": "text", "text": r}]}]} for c, s, q, r in FACTS]
    if a.mixed:
        text = [{"messages": [{"role": "user", "content": [{"type": "text", "text": q}]}, {"role": "assistant", "content": [{"type": "text", "text": r}]}]} for q, r in TEXT]
        rows = [text[0], rows[0], rows[1], text[1], rows[2], rows[3]]
    losses, stamps = [], []
    class Log:
        def __init__(s): s.b = ""
    args = MLXTrainingConfig(per_device_train_batch_size=a.bs, gradient_accumulation_steps=1, max_steps=a.steps, learning_rate=2e-4, logging_steps=1, output_dir=tempfile.mkdtemp(),
                             max_seq_length=512, seed=3407, use_cce=not a.no_cce, warmup_steps=2)
    trainer = MLXTrainer(model=model, tokenizer=processor, train_dataset=rows, args=args)
    mx.reset_peak_memory(); t = time.perf_counter()
    trainer.train()
    took, peak = time.perf_counter() - t, mx.get_peak_memory() / 2**30
    history = getattr(getattr(trainer, "state", None), "log_history", None) or getattr(trainer, "log_history", None) or []
    losses = [round(float(h["loss"]), 4) for h in history if "loss" in h]
    model.eval(); answers = []
    for c, s, q, r in FACTS:
        prompt = apply_chat_template(processor, model.config, q, num_images=1)
        out = mlx_vlm.generate(model, processor, prompt, image=[picture(c, s)], max_tokens=16, temperature=0.0, verbose=False)
        answers.append((getattr(out, "text", out).strip(), r))
    for q, r in TEXT if a.mixed else ():
        out = mlx_vlm.generate(model, processor, apply_chat_template(processor, model.config, q, num_images=0), max_tokens=16, temperature=0.0, verbose=False)
        print("TEXTROW", getattr(out, "text", out).strip(), "| want", r, flush=True)
    print("RESULT " + json.dumps(dict(arm=a.arm, mixed=a.mixed, zoo=unsloth_zoo.__file__, vlm=mlx_vlm.__version__, losses=losses, seconds=round(took, 1),
          step_s=round(took / a.steps, 3), peak_gib=round(peak, 3), right=sum(o.startswith(r) for o, r in answers), answers=[o for o, _ in answers])), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out"); p.add_argument("--arm"); p.add_argument("--mixed", action="store_true"); p.add_argument("--mixed-only", action="store_true")
    p.add_argument("--steps", type=int, default=40); p.add_argument("--bs", type=int, default=2); p.add_argument("--no-cce", action="store_true")
    a = p.parse_args()
    if a.arm:
        return child(a)
    base = tempfile.mkdtemp() + "/zoo_base"
    subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth-zoo", base], check=True)
    subprocess.run(["git", "-C", base, "checkout", "-q", BASE], check=True)
    import shutil
    test, k = "tests/test_mlx_training_e2e_metal.py", ["-k", "fastvlm or batch_norm", "-q", "-rfs", "-p", "no:cacheprovider"]
    shutil.copy(test, base + "/" + test)
    def suite(name, tree):
        r = subprocess.run([sys.executable, "-m", "pytest", test, *k], cwd=tree, env={**os.environ, "PYTHONPATH": tree}, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print("SUITE", name, r.returncode, "\n".join(r.stdout.splitlines()[-12:]), flush=True)
        return r.returncode
    bad = [suite("base", base) == 0, suite("head", os.getcwd()) != 0]
    results = []
    for mixed in (True,) if a.mixed_only else (False, True):
        for arm, tree in (("base", base), ("head", os.getcwd()), ("head", os.getcwd()), ("base", base)) if not mixed else (("base", base), ("head", os.getcwd()))[a.mixed_only:]:
            cmd = [sys.executable, os.path.abspath(__file__), "--arm", arm, "--steps", str(a.steps), "--bs", str(a.bs)] + ["--mixed"] * mixed + ["--no-cce"] * a.no_cce
            r = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": tree}, cwd=tempfile.mkdtemp(), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            line = [x for x in r.stdout.splitlines() if x.startswith("RESULT ")]
            print("\n".join(x for x in r.stdout.splitlines() if x.startswith("TEXTROW")), flush=True)
            print(arm, "mixed" if mixed else "pictures", line[0] if line else f"FAILED rc={r.returncode}\n" + r.stdout[-3000:], flush=True)
            results += [json.loads(line[0][7:])] if line else [dict(arm=arm, mixed=mixed, failed=True)]
    json.dump(results, open(a.out, "w"), indent=1)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "mlx-vlm==0.6.4"], check=True)
    bad += [suite("base mlx-vlm 0.6.4", base) == 0, suite("head mlx-vlm 0.6.4", os.getcwd()) != 0]
    heads = [r for r in results if r["arm"] == "head"]
    sys.exit(any(bad) or any(r.get("failed") or r["right"] < 4 for r in heads))


main()
