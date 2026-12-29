# -*- coding: utf-8 -*-
"""Task3 data preparation: eval subsets (SLAKE / VQA-RAD, open+closed),
preference subsets from MMedPO released curation, and stage-2 visual-noise
images (lesion-region blur using SLAKE masks).
"""
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def ok_image(p):
    try:
        if os.path.getsize(p) < 1000:
            return False
        with Image.open(p) as im:
            im.load()
        return True
    except Exception:
        return False

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parent / "raw_data"
OUT = ROOT.parent / "data"
SEED = 42


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    slake_img = RAW / "SLAKE/Slake1.0/imgs"
    vrad_img = RAW / "VQA_RAD_images"

    # ---- eval subsets ----
    sl = json.load(open(RAW / "SLAKE/Slake1.0/test.json"))
    sl = [x for x in sl if x.get("q_lang") == "en" and ok_image(slake_img / x["img_name"])]
    sl_closed = [x for x in sl if x["answer_type"] == "CLOSED"]
    sl_open = [x for x in sl if x["answer_type"] == "OPEN"]
    eval_sl = []
    for x in rng.sample(sl_closed, 30) + rng.sample(sl_open, 30):
        eval_sl.append({"id": f"slake_{x['qid']}", "image": str(slake_img / x["img_name"]),
                        "question": x["question"], "answer": x["answer"],
                        "type": x["answer_type"].lower(), "dataset": "SLAKE"})
    vr = json.load(open(RAW / "VQA_RAD_public.json"))
    vr = [x for x in vr if ok_image(vrad_img / x["image_name"])]
    vr_closed = [x for x in vr if str(x.get("answer_type", "")).strip() == "CLOSED"]
    vr_open = [x for x in vr if str(x.get("answer_type", "")).strip() == "OPEN"]
    eval_vr = []
    for x in rng.sample(vr_closed, 30) + rng.sample(vr_open, 20):
        eval_vr.append({"id": f"vrad_{x['qid']}", "image": str(vrad_img / x["image_name"]),
                        "question": x["question"], "answer": x["answer"],
                        "type": str(x["answer_type"]).strip().lower(), "dataset": "VQA-RAD"})
    json.dump(eval_sl, open(OUT / "eval_slake.json", "w"), indent=1)
    json.dump(eval_vr, open(OUT / "eval_vqarad.json", "w"), indent=1)
    print("eval slake", len(eval_sl), "eval vqa-rad", len(eval_vr))

    # ---- MIMIC-CXR-VQA public test subset (MiniMedMind mirror) ----
    mm = json.load(open(RAW / "mimic_test.json"))
    mm_img = RAW / "MIMIC_images/images"
    mm_closed = [x for x in mm if x.get("answer_type") == "CLOSED"
                 and (mm_img / x["image"]).exists()]
    mm_open = [x for x in mm if x.get("answer_type") == "OPEN"
               and (mm_img / x["image"]).exists()]
    eval_mm = []
    for x in rng.sample(mm_closed, min(25, len(mm_closed))) + rng.sample(mm_open, min(25, len(mm_open))):
        eval_mm.append({"id": f"mimic_{x['id']}", "image": str(mm_img / x["image"]),
                        "question": x["conversations"][0]["value"].replace("<image>\n", ""),
                        "answer": x["conversations"][1]["value"],
                        "type": x["answer_type"].lower(), "dataset": "MIMIC-CXR"})
    json.dump(eval_mm, open(OUT / "eval_mimic.json", "w"), indent=1)
    print("eval mimic", len(eval_mm))

    # ---- preference subsets (MMedPO released curation) ----
    pref = {}
    for name, img_root, n in [("slake", slake_img, 300), ("vqa-rad", vrad_img, 200)]:
        d = json.load(open(ROOT / f"repos/MMedPO/data/{name}_dpo_weighted.json"))
        keep = []
        for e in d:
            ip = img_root / e["image"]
            if not ip.exists():
                continue
            q = e["conversations"][0]["value"].replace("<image>\n", "")
            keep.append({"id": e["id"], "image": str(ip), "question": q,
                         "chosen": e["conversations"][1]["value"].strip(),
                         "rejected": e["rejected_conversations"][1]["value"].strip(),
                         "weight": float(e.get("weighted_score", 1.0))})
            if len(keep) >= n:
                break
        pref[name] = keep
        print(f"pref {name}: {len(keep)}")
    json.dump(pref, open(OUT / "pref_subset.json", "w"), indent=1)

    # ---- stage-2 visual noise (lesion blur via SLAKE mask) ----
    noised = OUT / "noised"
    noised.mkdir(exist_ok=True)
    n_noise = 0
    for e in pref["slake"]:
        ip = Path(e["image"])
        mask = ip.parent / "mask.png"
        if not mask.exists():
            continue
        img = Image.open(ip).convert("RGB")
        m = Image.open(mask).convert("L").resize(img.size)
        ma = np.asarray(m) > 127
        if ma.sum() < 50:
            continue
        blurred = img.filter(ImageFilter.GaussianBlur(6))
        arr = np.asarray(img).copy()
        arr[ma] = np.asarray(blurred)[ma]
        dst = noised / f"{e['id']}.jpg"
        Image.fromarray(arr).save(dst)
        e["noised_image"] = str(dst)
        n_noise += 1
    json.dump(pref, open(OUT / "pref_subset.json", "w"), indent=1)
    print("noised images:", n_noise)


if __name__ == "__main__":
    main()
