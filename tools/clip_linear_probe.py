"""CLIP baselines for the dish task: zero-shot and a PyTorch linear probe.

Inputs: the thumbnail zip and results/labels.csv (keyword-derived labels).
Outputs: results/linear_probe_cv.json and a photo-free chart. With --smoke the output
goes to results/linear_probe_smoke.json instead, so a smoke test never overwrites a
real result.

Two evaluations are reported, both grouped so thumbnails of one recipe never sit in
both train and test:
  holdout : one stratified 80/20 split. The Qwen script uses the SAME split, so the
            numbers are directly comparable (the test-set fingerprint proves it).
  cv      : 5-fold grouped cross-validation, pooled over all images (tighter interval).
It does not prove the labels are correct or that the model works on real meals.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `tools` and `nutrify` import

import numpy as np
import torch
import torch.nn.functional as F

from tools._dish_data import (
    bootstrap_ci,
    group_id,
    load_labels,
    macro_f1,
    open_image,
    paths_sha1,
    recall_at_k,
    stratified_kfold,
    stratified_split,
    write_json_result,
)

MODEL_NAME = "openai/clip-vit-large-patch14"
DIM = 768


def metric_row(scores: np.ndarray, true: np.ndarray, n_classes: int) -> dict:
    pred = scores.argmax(axis=1)
    correct = pred == true
    return {
        "n": int(len(true)),
        "recall@1": float(correct.mean()),
        "recall@3": recall_at_k(scores, true.tolist(), 3),
        "recall@5": recall_at_k(scores, true.tolist(), 5),
        "macro_f1": macro_f1(pred.tolist(), true.tolist(), n_classes),
        "recall@1_95ci": bootstrap_ci(correct.tolist(), seed=0),
    }


def fit_linear(x, y, n_classes, weight_decay, seed, epochs=300, lr=1e-2):
    """Full-batch training of one linear layer (a logistic-regression classifier)."""
    torch.manual_seed(seed)
    layer = torch.nn.Linear(DIM, n_classes).to(x.device)
    opt = torch.optim.AdamW(layer.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        loss = F.cross_entropy(layer(x), y, label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return layer


def train_probe(x, y, n_classes, seed):
    """Pick weight decay on a validation slice of the TRAIN data only, then refit on all of it."""
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed)).to(x.device)
    cut = max(1, int(0.8 * len(y)))
    fit_idx, val_idx = perm[:cut], perm[cut:]
    best_decay, best_loss = 1e-3, float("inf")
    for decay in (1e-4, 1e-3, 1e-2):
        layer = fit_linear(x[fit_idx], y[fit_idx], n_classes, decay, seed)
        with torch.no_grad():
            val_loss = F.cross_entropy(layer(x[val_idx]), y[val_idx]).item() if len(val_idx) else 0.0
        if val_loss < best_loss:
            best_decay, best_loss = decay, val_loss
    return fit_linear(x, y, n_classes, best_decay, seed), best_decay


def extract_features(rows, labels, zip_path, model, processor, device, batch_size, cache_path):
    """L2-normalised CLIP image features for the given row indices. Returns {path: vector}."""
    cache = {}
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        cache = dict(zip(data["paths"].tolist(), data["features"]))
    todo = [i for i in rows if labels[i]["path"] not in cache]
    with torch.no_grad():
        for start in range(0, len(todo), batch_size):
            images, kept = [], []
            for i in todo[start : start + batch_size]:
                image = open_image(zip_path, labels[i]["path"])
                if image is not None:
                    images.append(image)
                    kept.append(i)
            if not images:
                continue
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            if device == "cuda":
                pixels = pixels.half()  # the model is fp16 on GPU; inputs must match
            vectors = F.normalize(model.get_image_features(pixel_values=pixels).float(), dim=-1).cpu().numpy()
            for i, vec in zip(kept, vectors):
                cache[labels[i]["path"]] = vec
    if cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, paths=np.array(list(cache.keys())), features=np.stack(list(cache.values())))
    return cache


def text_embeddings(names, model, processor, device):
    prompts = [f"a photo of {name}, an Indian dish" for name in names]
    with torch.no_grad():
        tokens = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        return F.normalize(model.get_text_features(**tokens).float(), dim=-1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--labels", default="results/labels.csv")
    parser.add_argument("--smoke", action="store_true", help="16 train / 8 test images, no CV, separate output file")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max_train", type=int, default=None)
    parser.add_argument("--max_test", type=int, default=None)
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from transformers import CLIPModel, CLIPProcessor
    from nutrify.taxonomy import INDIAN_FOOD_TAXONOMY

    groups = [group_id(row["path"]) for row in labels]
    train_idx, test_idx, too_small = stratified_split(labels, groups, 0.20, args.seed)
    if args.smoke:
        max_train, max_test = 16, 8
    else:
        max_train, max_test = args.max_train, args.max_test
    if max_train is not None:
        train_idx = train_idx[:max_train]
    if max_test is not None:
        test_idx = test_idx[:max_test]
    test_hash = paths_sha1(labels, test_idx)  # the Qwen script must print the same value
    class_ids = sorted({row["canonical_id"] for row in labels})
    class_index = {cid: j for j, cid in enumerate(class_ids)}

    taxonomy = {food.canonical_id: food.english_name for food in INDIAN_FOOD_TAXONOMY}
    missing = [cid for cid in class_ids if cid not in taxonomy]
    if missing:
        raise SystemExit(f"Labels not in the taxonomy: {missing}")
    taxonomy_ids = sorted(taxonomy)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
    model = model.half() if device == "cuda" else model.float()
    model.eval()
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    limited_run = max_train is not None or max_test is not None
    needed = (
        sorted(set(train_idx) | set(test_idx))
        if args.smoke or limited_run
        else list(range(len(labels)))
    )
    cache_name = "clip_features_smoke.npz" if args.smoke else "clip_features.npz"
    feats = extract_features(
        needed, labels, args.zip, model, processor, device, args.batch_size, Path("artifacts") / cache_name
    )
    def readable(idx):
        return [i for i in idx if labels[i]["path"] in feats]
    unreadable = len(needed) - len(readable(needed))

    all_text = text_embeddings([taxonomy[c] for c in taxonomy_ids], model, processor, device)
    lab_text = text_embeddings([taxonomy[c] for c in class_ids], model, processor, device)

    def matrix(idx):
        return torch.tensor(np.stack([feats[labels[i]["path"]] for i in idx]), dtype=torch.float32).to(device)

    def truth(idx):
        return np.array([class_index[labels[i]["canonical_id"]] for i in idx])

    def evaluate(tr, te):
        """Train a probe on `tr`, score zero-shot and probe on `te`."""
        x_tr, y_tr = matrix(tr), torch.tensor(truth(tr)).to(device)
        probe, decay = train_probe(x_tr, y_tr, len(class_ids), args.seed)
        with torch.no_grad():
            train_acc = (probe(x_tr).argmax(1) == y_tr).float().mean().item()
            x_te = matrix(te)
            probe_scores = probe(x_te).cpu().numpy()
            zs_lab = (x_te @ lab_text.T).cpu().numpy()
            zs_all = (x_te @ all_text.T).cpu().numpy()
        return probe_scores, zs_lab, zs_all, decay, train_acc

    # ---- holdout (same split as the Qwen script) ----
    tr, te = readable(train_idx), readable(test_idx)
    probe_s, zs_lab, zs_all, decay, train_acc = evaluate(tr, te)
    y_te = truth(te)
    y_all = np.array([taxonomy_ids.index(labels[i]["canonical_id"]) for i in te])
    result = {
        "model": MODEL_NAME,
        "device": device,
        "seed": args.seed,
        "smoke": args.smoke,
        "n_classes": len(class_ids),
        "n_groups": len(set(groups)),
        "n_images": len(labels),
        "unreadable_images_skipped": unreadable,
        "split_mode": "stratified, recipe-grouped (groups = filename with list number/size/suffix stripped)",
        "debug_limits": {"max_train": max_train, "max_test": max_test},
        "classes_with_one_group_never_tested": too_small,
        "holdout": {
            "n_train": len(tr),
            "n_test": len(te),
            "test_set_sha1": test_hash,
            "zero_shot_all_taxonomy": metric_row(zs_all, y_all, len(taxonomy_ids)),
            "zero_shot_labelled_classes": metric_row(zs_lab, y_te, len(class_ids)),
            "probe": metric_row(probe_s, y_te, len(class_ids)),
            "probe_weight_decay": decay,
            "probe_train_accuracy": train_acc,
        },
        "caveats": [
            "labels are keyword-derived from recipe titles and not human-verified",
            "single-dish thumbnails only; says nothing about real multi-dish meals or portions",
            "images from the same website share a photo style, which a classifier can exploit",
        ],
    }

    # ---- 5-fold grouped CV, pooled ----
    if not args.smoke and max_train is None and max_test is None:
        pooled = {"probe": [], "zs": [], "truth": []}
        fold_acc = []
        for f, (ftr, fte) in enumerate(stratified_kfold(labels, groups, args.folds, args.seed), 1):
            ftr, fte = readable(ftr), readable(fte)
            if not fte:
                continue
            ps, zl, _, _, _ = evaluate(ftr, fte)
            yt = truth(fte)
            pooled["probe"].append(ps)
            pooled["zs"].append(zl)
            pooled["truth"].append(yt)
            fold_acc.append(float((ps.argmax(1) == yt).mean()))
            print(f"fold {f}: probe recall@1 {fold_acc[-1]:.3f}", flush=True)
        yt = np.concatenate(pooled["truth"])
        result["cv"] = {
            "folds": args.folds,
            "n_tested": int(len(yt)),
            "zero_shot_labelled_classes": metric_row(np.concatenate(pooled["zs"]), yt, len(class_ids)),
            "probe": metric_row(np.concatenate(pooled["probe"]), yt, len(class_ids)),
            "probe_recall@1_per_fold": fold_acc,
        }
        per_class = {}
        pred = np.concatenate(pooled["probe"]).argmax(1)
        for j, cid in enumerate(class_ids):
            if (yt == j).any():
                per_class[cid] = float((pred[yt == j] == j).mean())
        result["cv"]["probe_per_class_recall"] = per_class

        Path("results/figures").mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        names = ["Zero-shot (labelled classes)", "Linear probe"]
        ax.bar(
            np.arange(2) - 0.2,
            [result["holdout"]["zero_shot_labelled_classes"]["recall@1"], result["holdout"]["probe"]["recall@1"]],
            0.4,
            label="holdout",
        )
        ax.bar(
            np.arange(2) + 0.2,
            [result["cv"]["zero_shot_labelled_classes"]["recall@1"], result["cv"]["probe"]["recall@1"]],
            0.4,
            label="5-fold CV",
        )
        ax.set_xticks(range(2))
        ax.set_xticklabels(names)
        ax.set_ylim(0, 1)
        ax.set_ylabel("recall@1")
        ax.set_title("CLIP baselines (keyword labels, thumbnails)")
        ax.legend()
        fig.tight_layout()
        fig.savefig("results/figures/probe_vs_zeroshot.png")
        plt.close(fig)

    write_json_result(result, "results/linear_probe_cv.json", "results/linear_probe_smoke.json")
    print(json.dumps(result["holdout"], indent=2))
    memory = (
        f" | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB" if torch.cuda.is_available() else ""
    )
    print(
        f"Run summary: n_train={len(tr)} n_test={len(te)} "
        f"split={result['split_mode']} seed={args.seed} "
        f"elapsed={time.perf_counter() - run_started:.1f}s{memory}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
