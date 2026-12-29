# -*- coding: utf-8 -*-
"""Task3 evaluation: base / +SFT / +Self-Rewarding / +DPO / +MMedPO (+stage ablations)
on SLAKE & VQA-RAD (open + closed). Per-question scores saved for box plots.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import pandas as pd
import torch

import qwen_common as qc

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "data"
RES = ROOT.parent / "results"


def eval_method(method, limit=None, model_name="smolvlm", suffix=""):
    adapter = None if method == "base" else ROOT.parent / "runs" / method / "adapter"
    if adapter is not None and not adapter.exists():
        print("skip missing adapter", method)
        return None
    model, processor, device = qc.load_model(adapter=adapter, model=model_name)
    rows = []
    t0 = time.time()
    for ds in ("slake", "vqarad", "mimic"):
        data = json.load(open(OUT / f"eval_{ds}.json"))
        if limit:
            data = data[:limit]
        for i, e in enumerate(data):
            pred = qc.ask(model, processor, device, e["image"], e["question"])
            if e["type"] == "closed":
                score = qc.closed_hit(pred, e["answer"])
            else:
                score = qc.open_f1(pred, e["answer"])
            rows.append({"method": method, "dataset": e["dataset"], "id": e["id"],
                         "type": e["type"], "question": e["question"],
                         "answer": e["answer"], "prediction": pred, "score": score})
            if (i + 1) % 40 == 0:
                print(f"[{method}/{ds}] {i+1}/{len(data)} {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    rd = RES / (method + suffix)
    rd.mkdir(parents=True, exist_ok=True)
    df.to_csv(rd / "per_question.csv", index=False)
    summary = {}
    for ds in ("SLAKE", "VQA-RAD", "MIMIC-CXR"):
        for tp in ("closed", "open"):
            sub = df[(df.dataset == ds) & (df.type == tp)]
            summary[f"{ds}_{tp}"] = float(sub.score.mean()) if len(sub) else None
    json.dump(summary, open(rd / "summary.json", "w"), indent=1)
    print(f"[{method}] {summary} {time.time()-t0:.0f}s", flush=True)
    del model, processor
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+",
                    default=["base", "sft", "sr", "dpo", "mmedpo",
                             "mmedpo_s1", "mmedpo_s2", "mmedpo_s12"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="smolvlm")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    for m in args.methods:
        eval_method(m, args.limit, args.model, args.suffix)
