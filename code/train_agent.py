# -*- coding: utf-8 -*-
"""Agent-weighted DPO training (Agent 3 = trainee VLM SmolVLM2-256M, CPU fp32).

loss = -w_i * logsigmoid(beta * ((logp_c - logp_ref_c) - (logp_r - logp_ref_r)))
w_i from multi-agent arbitration (variants: full / noq / noc / none).
Memory: single model, batch 1, bounded seq, periodic gc, resume-skip.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

import memory_guard as mg
import qwen_common as qc

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RUNS = ROOT / "runs"
BETA = 0.1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()
    run_dir = RUNS / f"agent_{args.variant}"
    if (run_dir / "adapter").exists():
        print(f"[agent_{args.variant}] skip (done)", flush=True)
        return
    weights = json.load(open(DATA / "agent_weights.json"))[args.variant]
    pref = json.load(open(DATA / "pref_subset.json"))
    pairs = [e for e in pref["slake"] + pref["vqa-rad"] if qc.ok_image(e["image"])]
    mg.wait_headroom(f"train_{args.variant}_load", 3.0)
    model, processor, device = qc.load_model(device="cpu", model="smolvlm")
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, foreach=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    for step in range(args.steps):
        e = pairs[step % len(pairs)]
        w = float(weights.get(f"{e['dataset']}_{e['id']}", 1.0))
        lp_c = qc.response_logps(model, processor, device, e["image"], e["question"], e["chosen"])
        lp_r = qc.response_logps(model, processor, device, e["image"], e["question"], e["rejected"])
        with torch.no_grad():
            with model.disable_adapter():
                ref_c = qc.response_logps(model, processor, device, e["image"], e["question"], e["chosen"])
                ref_r = qc.response_logps(model, processor, device, e["image"], e["question"], e["rejected"])
        delta = (lp_c - ref_c) - (lp_r - ref_r)
        loss = -w * F.logsigmoid(BETA * delta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        log.append({"step": step, "loss": float(loss.item()), "weight": w})
        mg.every(f"train_{args.variant}", step, 20)
        if step % 20 == 0:
            print(f"[agent_{args.variant}] step {step} loss={loss.item():.4f} w={w:.2f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    model.save_pretrained(str(run_dir / "adapter"))
    processor.save_pretrained(str(run_dir / "adapter"))
    json.dump(log, open(run_dir / "train_log.json", "w"))
    del model, opt
    gc.collect()
    mg.release()
    mg.log(f"train_{args.variant}", "done_release")
    print(f"[agent_{args.variant}] done {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
