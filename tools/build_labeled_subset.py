import argparse
import collections
import csv
import os
import re
import urllib.parse
import zipfile

IDS = {
 "masala_dosa":r"masala dosa","plain_dosa":r"(plain|sada) dosa","plain_idli":r"\bidli\b","uttapam":r"utt?h?app?a(m)?\b",
 "medu_vada":r"med+hu? vada","appam":r"\bappam\b","sambar":r"samb[ah]r\b","rasam":r"\brasam\b","kanda_poha":r"\bpoha\b",
 "rava_upma":r"\bupma\b","moong_dal_khichdi":r"moong dal khichdi","sabudana_khichdi":r"sabudana khichdi",
 "paneer_butter_masala":r"paneer (butter masala|makhani|makhanwala)","palak_paneer":r"palak paneer","kadai_paneer":r"kadh?ai paneer",
 "matar_paneer":r"(matar|mutter) paneer","paneer_tikka":r"paneer tikka\b","shahi_paneer":r"shahi paneer",
 "aloo_gobi":r"(aloo|alu) gobh?i|gobh?i (aloo|alu)","bhindi_masala":r"bhindi masala","baingan_bharta":r"baing?an(\w* ka)? bharta|baigan bharta",
 "dum_aloo":r"dum (aloo|alu)","undhiyu":r"undhiy[ou]","samosa":r"samosa","pakora":r"pak[oa]r?[ao]|pakoda|bhajiya|bhajia",
 "pani_puri":r"pani puri|gol ?gappa","pav_bhaji":r"pav bhaji","dhokla":r"dhokla","bhel_puri":r"bhel puri","vada_pav":r"vada pav|wada pav",
 "butter_chicken":r"butter chicken|murgh makhani","chicken_tikka":r"chicken tikka\b","tandoori_chicken":r"tandoori chicken",
 "rogan_josh":r"rogan josh","fish_curry":r"fish curry","egg_curry":r"egg curry|anda curry","chicken_curry":r"chicken curry",
 "gulab_jamun":r"gulab jamun","rasgulla":r"ras(a)?gulla|rosogolla","kheer":r"\bkheer\b|\bpayasam\b","gajar_ka_halwa":r"gajar (ka )?halwa|carrot halwa",
 "jalebi":r"\bjalebi\b","mysore_pak":r"mysore pak","naan":r"\bnaan\b","aloo_paratha":r"(aloo|alu) paratha","plain_paratha":r"(plain|lachha) paratha",
 "puri":r"\b(poori|puri)\b","bhatura":r"bhatur[ae]","missi_roti":r"missi roti","thepla":r"thepla","jeera_rice":r"jeera rice",
 "curd_rice":r"curd rice","lemon_rice":r"lemon rice","ven_pongal":r"(ven|khara) pongal","tamarind_rice":r"puliyodharai|puliyogare|tamarind rice",
 "chicken_biryani":r"chicken (dum )?biryani","veg_biryani":r"(veg|vegetable)( dum)? biryani","mutton_biryani":r"mutton biryani",
 "peas_pulao":r"(matar|peas) pulao","kashmiri_pulao":r"kashmiri pulao","dal_tadka":r"dal tadka|tadka dal|dal fry","dal_makhani":r"dal makh?ni",
 "moong_dal":r"moong dal","chana_dal":r"chana dal","masoor_dal":r"masoor dal","rajma":r"\brajma\b","chole":r"\bchole\b|chana masala",
 "kala_chana":r"kala chana","coconut_chutney":r"coconut chutney",
}
DISTRACT = (r"bonda|halwa|cheela|chilla|kachori|vada|soup|salad|ladoo|laddoo|sandwich|pizza|burger|noodle|"
            r"pasta|cake|cookie|muffin|bread|wrap|roll|chaat|tikki|cutlet|pancake|paratha|pulao|biryani|"
            r"khichdi|fried rice|sushi|taco|burrito|enchilada|dosa|payasam|kheer|pakoda|pakora|upma|poha|"
            r"peanut|sauce|dip|pickle")

def clean(path):
    n = os.path.splitext(os.path.basename(urllib.parse.unquote(path)))[0]
    n = re.sub(r"_?400x320", "", n)
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", n).lower()).strip()

def label(name):
    hits = []
    for cid, pat in IDS.items():
        for m in re.finditer(r"(?<![a-z])(?:" + pat + r")", name):
            hits.append((m.end() - m.start(), cid, m.span()))
    if not hits:
        return None, "no match"
    hits.sort(reverse=True)
    top = {h[1] for h in hits if h[0] == hits[0][0]}
    if len(top) > 1:
        return None, "tie"
    cid, (s, e) = hits[0][1], hits[0][2]
    rest = name[:s] + " " + name[e:]
    if re.search(r"(?<![a-z])(?:" + DISTRACT + ")", rest):
        return None, "other dish word"
    return cid, "ok"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", default="results/labels.csv")
    ap.add_argument("--min-per-class", type=int, default=5)
    a = ap.parse_args()
    files = [n for n in zipfile.ZipFile(a.zip).namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))]
    rows, why = [], collections.Counter()
    for f in files:
        cid, reason = label(clean(f))
        why[reason] += 1
        if cid:
            rows.append((f, clean(f), cid))
    counts = collections.Counter(r[2] for r in rows)
    keep = [r for r in rows if counts[r[2]] >= a.min_per_class]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        csv.writer(fh).writerows([("path", "title", "canonical_id")] + keep)
    kc = collections.Counter(r[2] for r in keep)
    print(f"{len(files)} images | {why['ok']} labeled | {len(keep)} kept in {len(kc)} classes | dropped: {dict((k, v) for k, v in why.items() if k != 'ok')}")
    print(sorted(kc.items(), key=lambda x: -x[1]))

if __name__ == "__main__":
    main()
