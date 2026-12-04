"""Fine-tune Qwen2.5-VL-3B with 4-bit QLoRA to name the dish in a photo.

Inputs: the thumbnail zip and results/labels.csv (keyword-derived labels).
Outputs: a LoRA adapter in artifacts/ (gitignored, never publish it) and a result JSON.
With --smoke the run is tiny and writes results/qlora_smoke.json, so it can never
overwrite a real result.

The model is scored BEFORE and AFTER training on the same held-out images, two ways:
  free generation      : the model writes any text; invalid ids are counted.
  constrained decoding : the model may only spell one of the known dish ids.
The split is the same as in clip_linear_probe.py (the test-set fingerprint must match),
so the CLIP baselines in the result file are a fair comparison.
It does NOT prove the model works on real multi-dish meals or portions, the labels are
keyword-derived, and this is one run with one seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `tools` imports

import numpy as np
import torch

from tools._dish_data import (
    allowed_next_tokens,
    bootstrap_ci,
    build_token_trie,
    group_id,
    load_labels,
    open_image,
    paths_sha1,
    stratified_split,
    write_json_result,
)

MODEL_NAME = "Qwen/Qwen2.5-VL-3B-Instruct"
END_TOKEN = "<|im_end|>"
MIN_PIXELS = 64 * 28 * 28
MAX_PIXELS = 256 * 28 * 28
LOAD_IN_4BIT = True
QUANT_TYPE = "nf4"
DOUBLE_QUANT = True
COMPUTE_DTYPE = torch.float16
PRECISION = "fp16"
ATTENTION = "sdpa"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
LEARNING_RATE = 2e-4
EPOCHS = 2
GRAD_ACCUM = 8
SEED = 0


def build_prompt(class_ids):
    """Ask the model for one exact class id and no explanatory text."""
    return "Which Indian dish is shown? Choose exactly one id from: " + ", ".join(class_ids) + ". Answer with the id only."


def overlong_class_ids(tokenizer, class_ids, max_tokens=15):
    end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    return [
        class_id
        for class_id in class_ids
        if len(tokenizer(class_id, add_special_tokens=False).input_ids + [end_id]) > max_tokens
    ]


def warmup_steps_for(total_steps: int) -> int:
    return max(1, int(0.05 * total_steps))


def lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps - 1)
    return max(0.0, (total_steps - step - 1) / decay_steps)


def build_labels(input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Copy of input_ids where the prompt part is -100, so the loss ignores it.

    We want the model to learn only "image -> dish id". If the prompt tokens were
    trained on too, most of the loss would be about re-reading our own instruction.
    """
    labels = input_ids.clone()
    labels[..., :prompt_len] = -100
    return labels


def load_model(max_pixels: int = MAX_PIXELS):
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    quant = BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_quant_type=QUANT_TYPE,
        bnb_4bit_use_double_quant=DOUBLE_QUANT,
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,  # a T4 has no bf16, so fp16 compute
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        quantization_config=quant,
        torch_dtype=COMPUTE_DTYPE,
        attn_implementation=ATTENTION,
        device_map={"": 0},
    )
    processor = AutoProcessor.from_pretrained(MODEL_NAME, min_pixels=MIN_PIXELS, max_pixels=max_pixels)
    return model, processor


class NonFiniteLossError(Exception):
    pass


@torch.no_grad()
def evaluate(model, processor, prompt_text, rows, zip_path, class_ids, trie, end_id):
    """Score the model on `rows` with free generation and with constrained decoding."""
    model.eval()
    tokenizer = processor.tokenizer
    free_ok, constrained_ok, invalid, skipped = [], [], 0, 0
    for row in rows:
        image = open_image(zip_path, row["path"])
        if image is None:
            skipped += 1
            continue
        inputs = processor(text=[prompt_text], images=[image], return_tensors="pt").to("cuda")
        plen = inputs["input_ids"].shape[1]

        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        answer = tokenizer.decode(out[0, plen:], skip_special_tokens=True).strip()
        invalid += answer not in class_ids
        free_ok.append(answer == row["canonical_id"])

        def allowed(_batch, ids):
            return allowed_next_tokens(trie, ids[plen:].tolist(), end_id)

        out = model.generate(**inputs, max_new_tokens=16, do_sample=False, prefix_allowed_tokens_fn=allowed)
        answer = tokenizer.decode(out[0, plen:], skip_special_tokens=True).strip()
        constrained_ok.append(answer == row["canonical_id"])
    n = max(1, len(free_ok))
    return {
        "n_evaluated": len(free_ok),
        "n_skipped_unreadable": skipped,
        "free_generation": {
            "accuracy": float(np.mean(free_ok)) if free_ok else 0.0,
            "accuracy_95ci": bootstrap_ci(free_ok),
            "invalid_answer_rate": invalid / n,
        },
        "constrained_decoding": {
            "accuracy": float(np.mean(constrained_ok)) if constrained_ok else 0.0,
            "accuracy_95ci": bootstrap_ci(constrained_ok),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--labels", default="results/labels.csv")
    parser.add_argument("--smoke", action="store_true", help="16 train / 8 test images, 1 epoch, separate output files")
    parser.add_argument("--resume", action="store_true", help="continue from artifacts/qlora_dish after a disconnect")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--accum", type=int, default=GRAD_ACCUM)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--max_test", type=int, default=None)
    parser.add_argument("--max_pixels", type=int, default=MAX_PIXELS)
    args = parser.parse_args()
    run_started = time.perf_counter()
    if args.max_train is not None and args.max_train < 1:
        parser.error("--max_train must be at least 1")
    if args.max_test is not None and args.max_test < 1:
        parser.error("--max_test must be at least 1")
    for path, description in ((args.zip, "image archive"), (args.labels, "labels CSV")):
        if not Path(path).is_file():
            print(f"Missing {description}: {path}")
            return 2
    labels = load_labels(args.labels)
    if not labels:
        print(f"No usable labels found in {args.labels}")
        return 2
    if not torch.cuda.is_available():
        print("A CUDA GPU is required for this 4-bit experiment.")
        return 2
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    epochs = 1 if args.smoke else args.epochs
    tag = "qlora_smoke" if args.smoke else "qlora_dish"
    adapter_dir = Path("artifacts") / tag
    adapter_dir.mkdir(parents=True, exist_ok=True)

    groups = [group_id(r["path"]) for r in labels]
    train_idx, test_idx, too_small = stratified_split(labels, groups, 0.20, args.seed)
    if args.smoke:
        max_train, max_test = 16, 8
    else:
        max_train, max_test = args.max_train, args.max_test
    if max_train is not None:
        train_idx = train_idx[:max_train]
    if max_test is not None:
        test_idx = test_idx[:max_test]
    test_hash = paths_sha1(labels, test_idx)
    train_rows = [labels[i] for i in train_idx]
    test_rows = [labels[i] for i in test_idx]
    class_ids = sorted({r["canonical_id"] for r in labels})
    print(
        f"{len(train_rows)} train / {len(test_rows)} test / {len(class_ids)} classes "
        f"| stratified, recipe-grouped | seed {args.seed} | test sha1 {test_hash}"
    )

    model, processor = load_model(args.max_pixels)
    tokenizer = processor.tokenizer
    offending_ids = overlong_class_ids(tokenizer, class_ids)
    if offending_ids:
        print(f"Class ids plus the end token exceed 15 tokens: {offending_ids}")
        return 2
    end_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    prompt = build_prompt(class_ids)
    prompt_text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    trie = build_token_trie([tokenizer(c, add_special_tokens=False).input_ids + [end_id] for c in class_ids])

    # 1) baseline: the untouched 4-bit model (computed once; reused on --resume)
    baseline_file = adapter_dir / "baseline.json"
    if args.resume and baseline_file.exists():
        baseline_data = json.loads(baseline_file.read_text())
        if "baseline" in baseline_data and "max_pixels" in baseline_data:
            baseline = baseline_data["baseline"]
            baseline_max_pixels = baseline_data["max_pixels"]
        else:
            baseline = baseline_data
            baseline_max_pixels = MAX_PIXELS
    else:
        baseline_max_pixels = processor.image_processor.max_pixels
        baseline = evaluate(model, processor, prompt_text, test_rows, args.zip, class_ids, trie, end_id)
        baseline_file.write_text(
            json.dumps({"baseline": baseline, "max_pixels": baseline_max_pixels})
        )
    print("BASELINE (before fine-tuning):", json.dumps(baseline))

    # 2) attach LoRA adapters to the frozen 4-bit model
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGET_MODULES,
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # GradScaler needs fp32 trainable weights
    trainable = sum(p.numel() for p in params)
    print(f"Trainable parameters: {trainable:,}")

    steps_per_epoch = math.ceil(len(train_rows) / args.accum)
    total_steps = steps_per_epoch * epochs
    warmup = warmup_steps_for(total_steps)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: lr_scale(s, total_steps, warmup),
    )
    scaler = torch.amp.GradScaler("cuda")

    epochs_done = 0
    state_file = adapter_dir / "state.json"
    if args.resume and state_file.exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(str(adapter_dir / "adapter_model.safetensors")))
        epochs_done = json.loads(state_file.read_text())["epochs_done"]
        for _ in range(epochs_done * steps_per_epoch):  # fast-forward the LR schedule
            scheduler.step()
        print(f"Resumed after {epochs_done} finished epoch(s). Optimizer state is not restored.")

    # 3) training loop: one image per micro-step, gradients added up over `accum` images
    losses, started = [], time.time()
    log_path = Path("artifacts") / tag / "train_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume or not log_path.exists():
        with log_path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(("optimizer_step", "epoch", "train_loss"))
    with log_path.open("r", newline="", encoding="utf-8") as handle:
        logged_steps = list(csv.DictReader(handle))
    optimizer_step = int(logged_steps[-1]["optimizer_step"]) if logged_steps else 0

    def train_group(rows):
        nonlocal optimizer_step
        pixel_steps = (args.max_pixels, 128 * 28 * 28, MIN_PIXELS)
        group_losses = []
        while True:
            optimizer.zero_grad(set_to_none=True)
            group_losses.clear()
            try:
                for row in rows:
                    image = open_image(args.zip, row["path"])
                    if image is None:
                        continue
                    full = processor(
                        text=[prompt_text + row["canonical_id"] + END_TOKEN],
                        images=[image],
                        return_tensors="pt",
                    )
                    plen = processor(text=[prompt_text], images=[image], return_tensors="pt")["input_ids"].shape[1]
                    full["labels"] = build_labels(full["input_ids"], plen)
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = model(**full.to("cuda")).loss
                    if not torch.isfinite(loss):
                        raise NonFiniteLossError
                    scaler.scale(loss / args.accum).backward()
                    group_losses.append(loss.item())
                break
            except torch.cuda.OutOfMemoryError:
                smaller = next((pixels for pixels in pixel_steps if pixels < processor.image_processor.max_pixels), None)
                if smaller is None:
                    raise
                processor.image_processor.max_pixels = smaller
                torch.cuda.empty_cache()
                print(f"CUDA OOM: lowering max_pixels to {smaller} and retrying this optimizer step.")
        if group_losses:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer_step += 1
            losses.extend(group_losses)
            with log_path.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerow((optimizer_step, epoch + 1, float(np.mean(group_losses))))
        return group_losses

    try:
        model.train()
        model.config.use_cache = False
        for epoch in range(epochs_done, epochs):
            order = train_rows[:]
            random.Random(args.seed + epoch).shuffle(order)
            seen = 0
            pending = []
            for row in order:
                pending.append(row)
                if len(pending) == args.accum:
                    try:
                        group_losses = train_group(pending)
                    except NonFiniteLossError:
                        print("NON-FINITE LOSS: stopping. Do not report a result from this run.")
                        return 3
                    seen += len(group_losses)
                    pending.clear()
                    if seen and seen % 40 < args.accum:
                        print(
                            f"epoch {epoch + 1} image {seen}/{len(order)} "
                            f"loss(last40) {np.mean(losses[-40:]):.4f}",
                            flush=True,
                        )
            if pending:
                try:
                    group_losses = train_group(pending)
                except NonFiniteLossError:
                    print("NON-FINITE LOSS: stopping. Do not report a result from this run.")
                    return 3
                seen += len(group_losses)
            if not losses and not (args.resume and epochs_done >= epochs and logged_steps):
                print("No readable training images.")
                return 2
            model.save_pretrained(adapter_dir)  # checkpoint after every epoch
            state_file.write_text(json.dumps({"epochs_done": epoch + 1}))
    except torch.cuda.OutOfMemoryError:
        print("CUDA OOM at the minimum max_pixels setting; no result written.")
        return 2
    train_seconds = time.time() - started

    # 4) after
    model.config.use_cache = True
    after = evaluate(model, processor, prompt_text, test_rows, args.zip, class_ids, trie, end_id)
    after_max_pixels = processor.image_processor.max_pixels
    print("AFTER fine-tuning:", json.dumps(after))

    probe_file = Path("results/linear_probe_cv.json")
    clip = json.loads(probe_file.read_text())["holdout"] if probe_file.exists() and not args.smoke else None
    result = {
        "model": MODEL_NAME,
        "smoke": args.smoke,
        "method": (
            f"4-bit {QUANT_TYPE} + double quant, fp16 compute, LoRA "
            f"r={LORA_R} alpha={LORA_ALPHA} dropout {LORA_DROPOUT} on q/k/v/o of the language model"
        ),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "trainable_params": trainable,
        "epochs": epochs,
        "lr": args.lr,
        "grad_accum": args.accum,
        "seed": args.seed,
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "n_classes": len(class_ids),
        "train_seconds": round(train_seconds),
        "final_train_loss": None,
        "test_set_sha1": test_hash,
        "same_test_set_as_clip_probe": bool(clip and clip.get("test_set_sha1") == test_hash),
        "split_mode": "stratified, recipe-grouped",
        "max_pixels": processor.image_processor.max_pixels,
        "baseline_max_pixels": baseline_max_pixels,
        "after_max_pixels": after_max_pixels,
        "before_after_comparable": baseline_max_pixels == after_max_pixels,
        "classes_with_one_group_never_tested": too_small,
        "baseline_before_finetune": baseline,
        "after_finetune": after,
        "clip_zero_shot_same_split": clip["zero_shot_labelled_classes"] if clip else None,
        "clip_probe_same_split": clip["probe"] if clip else None,
        "caveats": [
            "keyword-derived labels, not human-verified",
            "one run, one seed",
            "single-dish thumbnails only; no multi-dish or portion evaluation",
            "not wired into the app; adapter must not be published (third-party images)",
        ],
    }
    if not result["before_after_comparable"]:
        result["caveats"].append(
            "Baseline and after-finetuning evaluations used different max_pixels settings and are not directly comparable."
        )
    with log_path.open("r", newline="", encoding="utf-8") as handle:
        final_log = list(csv.DictReader(handle))
    if final_log:
        last_epoch = max(int(row["epoch"]) for row in final_log)
        last_epoch_losses = [
            float(row["train_loss"]) for row in final_log if int(row["epoch"]) == last_epoch
        ]
        result["final_train_loss"] = float(np.mean(last_epoch_losses))
    write_json_result(result, "results/qlora_dish_results.json", "results/qlora_smoke.json")
    print(json.dumps(result, indent=2))
    memory = f" | peak GPU {result['peak_gpu_gb']:.2f} GB" if torch.cuda.is_available() else ""
    print(
        f"Run summary: n_train={len(train_rows)} n_test={len(test_rows)} "
        f"split={result['split_mode']} seed={args.seed} "
        f"elapsed={time.perf_counter() - run_started:.1f}s{memory}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
