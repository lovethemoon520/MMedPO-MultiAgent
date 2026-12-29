# -*- coding: utf-8 -*-
"""Task3 preference optimization on Qwen2.5-VL-3B (LoRA), MMedPO-style.

Methods:
  sft      : LoRA SFT on chosen responses
  dpo      : standard (unweighted) DPO on released preference pairs
  sr       : Self-Rewarding -- base samples 2 candidates, LLM-as-judge scores
             them against the reference, DPO on (high, low)
  mmedpo   : clinical-aware WEIGHTED DPO (weights = released weighted_score)
  mmedpo_s1 / mmedpo_s2 / mmedpo_s12 : preference-curation ablation
             s1 = textual hallucination pairs; s2 = visual lesion-noise pairs;
             s12 = merged.

DPO loss (per pair): -w * logsigmoid(beta * ((logp_c - logp_ref_c) - (logp_r - logp_ref_r)))
Reference log-probs use the frozen base (LoRA disabled), no extra model memory.
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

import qwen_common as qc

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "data"
RUNS = ROOT.parent / "runs"
BETA = 0.1


def get_peft(model):
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"],
                     task_type="CAUSAL_LM")
    return get_peft_model(model, cfg)


def pairs_for(method, pref):
    sl, vr = pref["slake"], pref["vqa-rad"]
    if method in ("dpo", "mmedpo", "sft"):
        return [(e["image"], e["question"], e["chosen"], e["image"], e["rejected"],
                 e["weight"] if method == "mmedpo" else 1.0) for e in sl + vr]
    if method == "mmedpo_s1":
        return [(e["image"], e["question"], e["chosen"], e["image"], e["rejected"], e["weight"])
                for e in sl + vr]
    if method == "mmedpo_s2":
        return [(e["image"], e["question"], e["chosen"], e["noised_image"], e["chosen"], e["weight"])
                for e in sl if e.get("noised_image")]
    if method == "mmedpo_s12":
        a = [(e["image"], e["question"], e["chosen"], e["image"], e["rejected"], e["weight"])
             for e in sl + vr]
        b = [(e["image"], e["question"], e["chosen"], e["noised_image"], e["chosen"], e["weight"])
             for e in sl if e.get("noised_image")]
        return a + b
    raise ValueError(method)


def sr_pairs(model, processor, device, pref, n=40):
    """Self-Rewarding: sample two candidates, judge vs reference, keep (best, worst)."""
    pairs = []
    pool = (pref["slake"] + pref["vqa-rad"])[:n]
    for e in pool:
        cands = []
        for _ in range(2):
            inputs, _ = qc.build_inputs(processor, e["image"], e["question"], None, device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=24, do_sample=True,
                                     temperature=0.9, top_p=0.9,
                                     pad_token_id=processor.tokenizer.eos_token_id)
            gen = out[0][inputs["input_ids"].shape[1]:]
            cands.append(processor.tokenizer.decode(gen, skip_special_tokens=True).strip())
        scores = []
        for c in cands:
            judge_q = (f"Question: {e['question']}\nReference answer: {e['chosen']}\n"
                       f"Candidate answer: {c}\nRate the candidate's factual correctness "
                       f"from 0 to 10. Reply with a single number.")
            scores.append(qc.ask(model, processor, device, e["image"], judge_q, 4))
        def num(s):
            m = __import__("re").search(r"\d+(\.\d+)?", s)
            return float(m.group()) if m else 0.0
        s0, s1 = num(scores[0]), num(scores[1])
        hi, lo = (cands[0], cands[1]) if s0 >= s1 else (cands[1], cands[0])
        if hi.strip().lower() == lo.strip().lower():
            continue
        pairs.append((e["image"], e["question"], hi, e["image"], lo, 1.0))
        if len(pairs) % 10 == 0:
            print(f"[sr] curated {len(pairs)}", flush=True)
    return pairs


def train(method, steps, lr, model_name="smolvlm"):
    device = "cpu" if model_name == "smolvlm" else ("mps" if torch.backends.mps.is_available() else "cpu")
    model, processor, device = qc.load_model(device, model=model_name)
    pref = json.load(open(OUT / "pref_subset.json"))
    if method == "sr":
        pairs = sr_pairs(model, processor, device, pref)
        print("SR pairs:", len(pairs), flush=True)
    else:
        pairs = pairs_for(method, pref)
    model = get_peft(model)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, foreach=False)
    run_dir = RUNS / method
    run_dir.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    idx = 0
    for step in range(steps):
        e = pairs[idx % len(pairs)]
        idx += 1
        img_c, q, txt_c, img_r, txt_r, w = e
        if method == "sft":
            inputs, plen = qc.build_inputs(processor, img_c, q, txt_c, device)
            ids = inputs["input_ids"]
            logits = model(**inputs).logits[0]
            if device == "mps":
                torch.mps.synchronize()
            logp = torch.log_softmax(logits.float(), -1)
            tgt = ids[0, plen:]
            lp = logp[plen - 1:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)
            loss = -lp.mean()
        else:
            lp_c = qc.response_logps(model, processor, device, img_c, q, txt_c)
            lp_r = qc.response_logps(model, processor, device, img_r, q, txt_r)
            with torch.no_grad():
                with model.disable_adapter():
                    ref_c = qc.response_logps(model, processor, device, img_c, q, txt_c)
                    ref_r = qc.response_logps(model, processor, device, img_r, q, txt_r)
            delta = (lp_c - ref_c) - (lp_r - ref_r)
            loss = -w * F.logsigmoid(BETA * delta)
        loss.backward()
        if device == "mps":
            torch.mps.synchronize()
        opt.step()
        if device == "mps":
            torch.mps.synchronize()
        opt.zero_grad()
        log.append({"step": step, "loss": float(loss.item())})
        if step % 20 == 0:
            print(f"[{method}] step {step} loss={loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    model.save_pretrained(str(run_dir / "adapter"))
    processor.save_pretrained(str(run_dir / "adapter"))
    json.dump(log, open(run_dir / "train_log.json", "w"))
    print(f"[{method}] done {time.time()-t0:.0f}s -> {run_dir}", flush=True)
    del model, opt, pairs
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--model", default="smolvlm")
    args = ap.parse_args()
    torch.manual_seed(42)
    train(args.method, args.steps, args.lr, args.model)
