# -*- coding: utf-8 -*-
"""Multi-agent curation for the final project (MMedPO-MultiAgent).

Agent 1 (quality, INDEPENDENT text LLM Qwen2.5-0.5B): scores chosen/rejected
        factual correctness -> margin -> quality weight. Fixes Task3's
        self-judge bias (judge != trainee).
Agent 2 (visual-grounding / modality-conflict, trainee VLM as DIAGNOSTIC):
        delta = logp(chosen|image) - logp(chosen|lesion-noised image).
        High delta = response relies on lesion evidence; low = language bias.
Arbitration: combine quality & grounding; down-weight pairs where the two
        agents disagree (modality conflict), trusting visual evidence.

Each phase loads ONE model, checkpoints incrementally, releases on exit.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch

import memory_guard as mg
import qwen_common as qc

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
JUDGE = ROOT / "models" / "Qwen2.5-0.5B-Instruct"


def sig(x):
    return 1 / (1 + math.exp(-x))


def load_pairs():
    pref = json.load(open(DATA / "pref_subset.json"))
    pairs = pref["slake"] + pref["vqa-rad"]
    for e, tag in zip(pairs, ["SLAKE"]*len(pref["slake"]) + ["VQA-RAD"]*len(pref["vqa-rad"])):
        e.setdefault("dataset", tag)
    good = [e for e in pairs if qc.ok_image(e["image"])]
    print(f"[pairs] kept {len(good)}/{len(pairs)} (dropped corrupt images)", flush=True)
    return good


def phase_quality():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mg.wait_headroom("quality_load", 2.0)
    tok = AutoTokenizer.from_pretrained(str(JUDGE))
    judge = AutoModelForCausalLM.from_pretrained(str(JUDGE), torch_dtype=torch.float32,
                                                device_map="cpu", low_cpu_mem_usage=True)
    judge.eval()
    out_p = DATA / "agent_quality.json"
    done = json.load(open(out_p)) if out_p.exists() else {}
    pairs = load_pairs()
    t0 = time.time()
    for i, e in enumerate(pairs):
        key = f"{e['dataset']}_{e['id']}"
        if key in done:
            continue
        scores = {}
        for tag, txt in [("chosen", e["chosen"]), ("rejected", e["rejected"])]:
            prompt = (f"Question: {e['question']}\nCandidate answer: {txt}\n"
                      f"As an independent medical QA reviewer, rate the candidate's "
                      f"factual correctness and medical plausibility from 0 to 10. "
                      f"Reply with a single number.")
            ids = tok(prompt, return_tensors="pt").input_ids
            with torch.no_grad():
                out = judge.generate(ids, max_new_tokens=6, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            txt_out = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
            m = re.search(r"\d+(\.\d+)?", txt_out)
            scores[tag] = float(m.group()) if m else 5.0
        done[key] = scores
        if i % 25 == 0:
            json.dump(done, open(out_p, "w"))
            mg.check("quality", 4.0)
            print(f"[quality] {i}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
    json.dump(done, open(out_p, "w"))
    del judge, tok
    mg.release()
    mg.log("quality", "done_release")
    print(f"[quality] done {len(done)} {time.time()-t0:.0f}s", flush=True)


def phase_grounding():
    mg.wait_headroom("grounding_load", 3.0)
    model, processor, device = qc.load_model(device="cpu", model="smolvlm")
    model.eval()
    out_p = DATA / "agent_grounding.json"
    done = json.load(open(out_p)) if out_p.exists() else {}
    pairs = load_pairs()
    t0 = time.time()
    for i, e in enumerate(pairs):
        key = f"{e['dataset']}_{e['id']}"
        if key in done:
            continue
        with torch.no_grad():
            lp_img = qc.response_logps(model, processor, device, e["image"], e["question"], e["chosen"])
            if e.get("noised_image"):
                lp_noi = qc.response_logps(model, processor, device, e["noised_image"], e["question"], e["chosen"])
                delta = float(lp_img - lp_noi)
            else:
                delta = 0.0
        done[key] = {"delta": delta, "has_noised": bool(e.get("noised_image"))}
        if i % 25 == 0:
            json.dump(done, open(out_p, "w"))
            mg.check("grounding", 4.0)
            print(f"[grounding] {i}/{len(pairs)} {time.time()-t0:.0f}s", flush=True)
    json.dump(done, open(out_p, "w"))
    del model, processor
    mg.release()
    mg.log("grounding", "done_release")
    print(f"[grounding] done {len(done)} {time.time()-t0:.0f}s", flush=True)


def phase_weights():
    q = json.load(open(DATA / "agent_quality.json"))
    g = json.load(open(DATA / "agent_grounding.json"))
    pairs = load_pairs()
    variants = {"full": {}, "noq": {}, "noc": {}, "none": {}, "filter": {}}
    n_conflict = 0
    for e in pairs:
        key = f"{e['dataset']}_{e['id']}"
        margin = q[key]["chosen"] - q[key]["rejected"]
        delta = g[key]["delta"]
        w_q = 0.1 + 0.9 * sig(margin / 2.0)
        w_g = 0.1 + 0.9 * sig(delta / 2.0) if g[key]["has_noised"] else 1.0
        conflict = (margin > 0 and delta < 0) or (margin < 0 and delta > 0)
        cf = 0.7 if conflict else 1.0
        n_conflict += conflict
        variants["full"][key] = w_q * w_g * cf
        variants["noq"][key] = w_g
        variants["noc"][key] = w_q
        variants["none"][key] = 1.0
        variants["filter"][key] = 1.0 if (margin >= 0 and not conflict) else 0.0
    for k in variants:  # normalize to mean 1 so total gradient signal is preserved
        vals = list(variants[k].values())
        mu = sum(vals) / len(vals)
        variants[k] = {kk: v / mu for kk, v in variants[k].items()}
    json.dump(variants, open(DATA / "agent_weights.json", "w"), indent=1)
    print(f"[weights] pairs={len(pairs)} conflicts={n_conflict}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["quality", "grounding", "weights"])
    args = ap.parse_args()
    {"quality": phase_quality, "grounding": phase_grounding, "weights": phase_weights}[args.phase]()
