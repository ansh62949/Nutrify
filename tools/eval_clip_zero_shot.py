import argparse
import collections
import csv
import io
import json
import os
import random
import time
import zipfile
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from fastapi.testclient import TestClient
from backend.main import app

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--labels", default="results/labels.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    foods = TestClient(app).get("/taxonomy/foods").json()
    ids = [f["canonical_id"] for f in foods]
    prompts = [f"a photo of {f['english_name']}, an Indian dish" for f in foods]
    rows = list(csv.DictReader(open(a.labels)))
    assert all(r["canonical_id"] in ids for r in rows), "label not in taxonomy"

    model = CLIPModel.from_pretrained(a.model).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(a.model)
    with torch.no_grad():
        t = proc(text=prompts, return_tensors="pt", padding=True).to(dev)
        txt = torch.nn.functional.normalize(model.get_text_features(**t), dim=-1)

    zf = zipfile.ZipFile(a.zip)
    ok = []
    for r in rows:
        try:
            Image.open(io.BytesIO(zf.read(r["path"]))).convert("RGB")
            ok.append(r)
        except Exception:
            print("skipping unreadable image:", r["path"])
    print(len(rows) - len(ok), "unreadable images skipped,", len(ok), "kept")
    rows = ok
    ranks, preds = [], []
    for i in range(0, len(rows), a.bs):
        batch = rows[i:i + a.bs]
        imgs = [Image.open(io.BytesIO(zf.read(r["path"]))).convert("RGB") for r in batch]
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt").to(dev)
            img = torch.nn.functional.normalize(model.get_image_features(**x), dim=-1)
            sims = img @ txt.T
        order = sims.argsort(dim=-1, descending=True).cpu().numpy()
        for r, o in zip(batch, order):
            ranked = [ids[j] for j in o]
            ranks.append(ranked.index(r["canonical_id"]) + 1)
            preds.append(ranked[0])
    ranks = np.array(ranks)
    n = len(ranks)

    def rec(k): return float((ranks <= k).mean())
    boot = [float((ranks[np.random.randint(0, n, n)] <= 1).mean()) for _ in range(2000)]
    per = collections.defaultdict(list)
    for r, k in zip(rows, ranks):
        per[r["canonical_id"]].append(k)
    per_class = {c: {"n": len(v), "recall@1": float(np.mean(np.array(v) <= 1)), "recall@5": float(np.mean(np.array(v) <= 5))}
                 for c, v in sorted(per.items())}
    confus = collections.Counter((r["canonical_id"], p) for r, p in zip(rows, preds) if r["canonical_id"] != p)

    res = {"model": a.model, "device": dev, "n_images": n, "n_classes": len(per), "n_candidates": len(ids),
           "recall@1": rec(1), "recall@3": rec(3), "recall@5": rec(5),
           "recall@1_95ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "macro_recall@1": float(np.mean([v["recall@1"] for v in per_class.values()])),
           "chance_recall@1": 1 / len(ids), "mean_rank": float(ranks.mean()),
           "top_confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in confus.most_common(15)],
           "per_class": per_class, "prompt_template": "a photo of {english_name}, an Indian dish",
           "label_source": "recipe title keyword match; not human-verified", "seed": a.seed,
           "run_date": time.strftime("%Y-%m-%d")}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/clip_zero_shot_results.json", "w"), indent=2)

    md = [f"# CLIP zero-shot on {n} title-labeled thumbnails ({res['n_classes']} dishes, {len(ids)} candidates)\n",
          f"Model `{a.model}`, run {res['run_date']}. Labels are keyword-derived from recipe titles and not human-verified.\n",
          "| Metric | Value |", "|---|---|",
          f"| recall@1 | {res['recall@1']:.3f} (95% CI {res['recall@1_95ci'][0]:.3f}-{res['recall@1_95ci'][1]:.3f}) |",
          f"| recall@3 | {res['recall@3']:.3f} |", f"| recall@5 | {res['recall@5']:.3f} |",
          f"| macro recall@1 | {res['macro_recall@1']:.3f} |", f"| chance recall@1 | {res['chance_recall@1']:.3f} |\n",
          "## Most common confusions\n", "| True | Predicted | Count |", "|---|---|---|"]
    md += [f"| {c['true']} | {c['pred']} | {c['count']} |" for c in res["top_confusions"]]
    md += ["\n## Per class\n", "| Dish | n | recall@1 | recall@5 |", "|---|---|---|---|"]
    md += [f"| {c} | {v['n']} | {v['recall@1']:.2f} | {v['recall@5']:.2f} |" for c, v in per_class.items()]
    open(f"{a.out}/clip_zero_shot_results.md", "w").write("\n".join(md) + "\n")
    print(json.dumps({k: res[k] for k in ["n_images", "n_classes", "recall@1", "recall@3", "recall@5",
                                           "recall@1_95ci", "macro_recall@1", "chance_recall@1"]}, indent=2))

if __name__ == "__main__":
    main()
