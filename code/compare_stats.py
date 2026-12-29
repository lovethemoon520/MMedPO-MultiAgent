# -*- coding: utf-8 -*-
"""Final-project comparison & statistics: new multi-agent methods vs Task3
baselines on the SAME eval subsets; paired tests; bubble (efficiency) data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
ANA = RES / "analysis"
ANA.mkdir(parents=True, exist_ok=True)

BASE = ["base", "sft", "sr", "dpo", "mmedpo"]
NEW = ["agent_full", "agent_noq", "agent_noc", "agent_none", "agent_filter"]
LABEL = {"base": "Base(SmolVLM2)", "sft": "+SFT", "sr": "+Self-Rewarding",
         "dpo": "+DPO", "mmedpo": "+MMedPO",
         "agent_full": "MultiAgent-Full", "agent_noq": "MA w/o Quality",
         "agent_noc": "MA w/o Conflict", "agent_none": "MA w/o Agents(=DPO)", "agent_filter": "MA-Filter"}
DSS = ["SLAKE", "VQA-RAD", "MIMIC-CXR"]


def load(m):
    for cand in [RES / m / "summary.json", RES / "baselines" / m / "summary.json"]:
        if cand.exists():
            return json.load(open(cand))
    return None


def per_q(m):
    for cand in [RES / m / "per_question.csv", RES / "baselines" / m / "per_question.csv"]:
        if cand.exists():
            return pd.read_csv(cand)
    return None


def main():
    rows = []
    for m in BASE + NEW:
        s = load(m)
        if s is None:
            continue
        row = {"method": LABEL.get(m, m)}
        for ds in DSS:
            row[f"{ds}_closed"] = s.get(f"{ds}_closed")
            row[f"{ds}_open"] = s.get(f"{ds}_open")
        rows.append(row)
    comp = pd.DataFrame(rows)
    comp.to_csv(ANA / "comparison_table.csv", index=False)
    print(comp.round(3).to_string(index=False))

    # paired tests: each new method vs dpo and vs base, per dataset/type
    tests = []
    for m in NEW:
        pm = per_q(m)
        if pm is None:
            continue
        for ref in ["dpo", "base"]:
            pr = per_q(ref)
            if pr is None:
                continue
            j = pm.merge(pr, on=["dataset", "id", "type"], suffixes=("_new", "_ref"))
            for ds in DSS:
                for tp in ["closed", "open"]:
                    sub = j[(j.dataset == ds) & (j.type == tp)]
                    if len(sub) < 5:
                        continue
                    a, b = sub.score_new.values, sub.score_ref.values
                    try:
                        w = stats.wilcoxon(a, b)
                        wp = float(w.pvalue)
                    except ValueError:
                        wp = float("nan")
                    t = stats.ttest_rel(a, b)
                    tests.append({"method": LABEL.get(m, m), "ref": LABEL.get(ref, ref),
                                  "dataset": ds, "type": tp, "n": len(sub),
                                  "mean_new": a.mean(), "mean_ref": b.mean(),
                                  "wilcoxon_p": wp, "ttest_p": float(t.pvalue),
                                  "wins": int((a > b).sum()), "losses": int((a < b).sum())})
    pd.DataFrame(tests).to_csv(ANA / "stats_tests.csv", index=False)

    # bubble / efficiency telemetry
    tel = ROOT / "logs" / "memory_telemetry.csv"
    peak = {}
    if tel.exists():
        t = pd.read_csv(tel)
        for ph, g in t.groupby("phase"):
            peak[ph] = float(g.rss_gb.max())
    json.dump(peak, open(ANA / "memory_peak.json", "w"), indent=1)
    print("analysis ->", ANA)


if __name__ == "__main__":
    main()
