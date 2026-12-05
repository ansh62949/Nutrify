import argparse
import csv
import io
import json
import os
import random
import zipfile
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from fastapi.testclient import TestClient
from backend.main import app

KEYS = ["calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--labels", default="results/labels_reviewed.csv")
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--gallery", default="/content/demo_gallery.png")  # contains images: keep OUT of the repo
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    client = TestClient(app)
    foods = client.get("/taxonomy/foods").json()
    ids = [f["canonical_id"] for f in foods]
    byid = {f["canonical_id"]: f for f in foods}
    per100 = {}
    for cid in ids:
        r = client.get(f"/nutrition/lookup/{cid}")
        per100[cid] = r.json().get("per_100g") if r.status_code == 200 else None

    def nut(cid):
        p = per100.get(cid)
        if not p:
            return None
        g = byid[cid]["typical_serving_g"]
        return {k: round(float(p.get(k, 0.0)) * g / 100.0, 1) for k in KEYS}

    rows = list(csv.DictReader(open(a.labels)))
    zf = zipfile.ZipFile(a.zip)
    model = CLIPModel.from_pretrained(a.model).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(a.model)
    prompts = [f"a photo of {f['english_name']}, an Indian dish" for f in foods]
    with torch.no_grad():
        t = proc(text=prompts, return_tensors="pt", padding=True).to(dev)
        txt = torch.nn.functional.normalize(model.get_text_features(**t), dim=-1)

    recs = []
    for i in range(0, len(rows), a.bs):
        batch, imgs = [], []
        for r in rows[i:i + a.bs]:
            try:
                imgs.append(Image.open(io.BytesIO(zf.read(r["path"]))).convert("RGB"))
                batch.append(r)
            except Exception:
                pass
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt").to(dev)
            img = torch.nn.functional.normalize(model.get_image_features(**x), dim=-1)
            order = (img @ txt.T).argsort(dim=-1, descending=True).cpu().numpy()
        for r, im, o in zip(batch, imgs, order):
            recs.append({"row": r, "img": im, "top3": [ids[j] for j in o[:3]]})

    # nutrition error caused by recognition, at the SAME typical serving (portion is not estimated)
    cand = [nut(c) for c in ids if nut(c)]
    err = {k: [] for k in KEYS}
    rnd = {k: [] for k in KEYS}
    within20 = []
    for rc in recs:
        tn, pn = nut(rc["row"]["canonical_id"]), nut(rc["top3"][0])
        if not tn or not pn:
            continue
        for k in KEYS:
            err[k].append(abs(pn[k] - tn[k]))
            rnd[k].append(float(np.mean([abs(c[k] - tn[k]) for c in cand])))
        within20.append(abs(pn["calories_kcal"] - tn["calories_kcal"]) <= 0.2 * max(tn["calories_kcal"], 1e-9))
    summary = {"n_images": len(err["calories_kcal"]),
               "mae_vs_title_label": {k: round(float(np.mean(v)), 1) for k, v in err.items()},
               "mae_random_dish_baseline": {k: round(float(np.mean(v)), 1) for k, v in rnd.items()},
               "calories_within_20pct": round(float(np.mean(within20)), 3),
               "note": "typical serving from taxonomy; portion not estimated; labels from titles"}

    sample = random.sample(recs, min(a.n, len(recs)))
    table = []
    for rc in sample:
        p, tl = rc["top3"][0], rc["row"]["canonical_id"]
        n = nut(p) or {k: None for k in KEYS}
        table.append({"title": rc["row"]["title"][:60], "label": tl, "predicted": p,
                      "top3": ", ".join(rc["top3"]), "match": p == tl,
                      "serving_g": byid[p]["typical_serving_g"], **n})
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/demo_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    json.dump(summary, open(f"{a.out}/demo_summary.json", "w"), indent=2)
    md = ["# Image to dish to nutrition demo (estimates)\n",
          "Dish from zero-shot CLIP; nutrition = per-100 g record x typical serving. Portion is NOT estimated from the image.\n",
          f"Random sample of {len(table)} images (seed {a.seed}), not hand-picked.\n",
          "| Title | Label | Predicted | Serving g | kcal | Protein g | Carbs g | Fat g | Fiber g | Match |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        md.append(f"| {t['title']} | {t['label']} | {t['predicted']} | {t['serving_g']} | {t['calories_kcal']} | "
                  f"{t['protein_g']} | {t['carbohydrates_g']} | {t['fat_g']} | {t['fiber_g']} | {'yes' if t['match'] else 'no'} |")
    md += ["\n## Nutrition error caused by recognition (whole set)\n", "| Nutrient | MAE using CLIP dish | MAE random dish |", "|---|---|---|"]
    md += [f"| {k} | {summary['mae_vs_title_label'][k]} | {summary['mae_random_dish_baseline'][k]} |" for k in KEYS]
    md.append(f"\nCalories within 20% of the labeled dish's value: {summary['calories_within_20pct']:.1%} of {summary['n_images']} images.")
    open(f"{a.out}/demo_results.md", "w").write("\n".join(md) + "\n")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cols = 4
        rws = (len(sample) + cols - 1) // cols
        fig, axes = plt.subplots(rws, cols, figsize=(4.2 * cols, 4.6 * rws))
        for ax in np.array(axes).flat:
            ax.axis("off")
        for ax, rc, t in zip(np.array(axes).flat, sample, table):
            ax.imshow(rc["img"])
            ax.set_title(f"{t['predicted']}\n{t['calories_kcal']} kcal | {t['protein_g']} g protein\n(label: {t['label']})", fontsize=9)
        plt.tight_layout()
        plt.savefig(a.gallery, dpi=110)
        plt.close()
        print("gallery (do NOT commit):", a.gallery)
    except Exception as e:
        print("gallery skipped:", e)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
