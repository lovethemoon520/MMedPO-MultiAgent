# -*- coding: utf-8 -*-
"""Final-project figures: box plots, bubble (workload/efficiency), memory
telemetry, and EDITABLE architecture diagrams (PPTX shapes + SVG, non-AIGC)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = ["DejaVu Sans"]

METHODS = ["base", "sft", "sr", "dpo", "mmedpo", "agent_none", "agent_noc", "agent_noq", "agent_full", "agent_filter"]
LAB = {"base": "Base", "sft": "+SFT", "sr": "+Self-Reward", "dpo": "+DPO", "mmedpo": "+MMedPO",
       "agent_none": "MA-none", "agent_noc": "MA-noConflict", "agent_noq": "MA-noQuality",
       "agent_full": "MA-Full", "agent_filter": "MA-Filter"}


def per_q(m):
    for c in [RES / m / "per_question.csv", RES / "baselines" / m / "per_question.csv"]:
        if c.exists():
            return pd.read_csv(c)
    return None


def boxes():
    dfs = {m: per_q(m) for m in METHODS}
    avail = [m for m in METHODS if dfs[m] is not None]
    if not avail:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, tp, title in [(axes[0], "open", "Open (token F1)"), (axes[1], "closed", "Closed (hit)")]:
        data = [dfs[m][dfs[m].type == tp].score.values for m in avail]
        ax.boxplot(data, tick_labels=[LAB[m] for m in avail], showmeans=True)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=40, labelsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "box_methods.png", dpi=160)
    plt.close(fig)
    av = [m for m in ["agent_none", "agent_noc", "agent_noq", "agent_full", "agent_filter"] if dfs.get(m) is not None]
    if av:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.boxplot([dfs[m][dfs[m].type == "open"].score.values for m in av],
                   tick_labels=[LAB[m] for m in av], showmeans=True)
        ax.set_title("Multi-agent ablation (open F1)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        fig.savefig(FIG / "box_ablation.png", dpi=160)
        plt.close(fig)


def bubble():
    # workload: params(M) & approx LLM tokens & mean eval latency
    rows = []
    tok_train = {"agent_none": 100 * 4 * 85, "agent_noc": 100 * 4 * 85,
                 "agent_noq": 100 * 4 * 85, "agent_full": 100 * 4 * 85}
    for m in METHODS:
        df = per_q(m)
        if df is None:
            continue
        acc = df[df.type == "closed"].score.mean()
        lat = df.attrs.get("latency", None)
        rows.append({"method": LAB[m], "params_M": 256 + (16 if m.startswith("agent") or m in ("sft", "dpo", "mmedpo", "sr") else 0),
                     "tokens_k": (tok_train.get(m, 0) + len(df) * 30) / 1000,
                     "closed_acc": acc})
    b = pd.DataFrame(rows)
    b.to_csv(RES / "analysis" / "bubble_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for _, r in b.iterrows():
        ax.scatter(r.tokens_k, r.closed_acc * 100, s=r.params_M * 3, alpha=0.6,
                   edgecolors="k", label=r.method)
        ax.annotate(r.method, (r.tokens_k, r.closed_acc * 100), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("LLM tokens consumed (k)")
    ax.set_ylabel("Closed accuracy (%)")
    ax.set_title("Workload / efficiency bubble (size = params M)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "bubble.png", dpi=160)
    plt.close(fig)


def memory_plot():
    tel = ROOT / "logs" / "memory_telemetry.csv"
    if not tel.exists():
        return
    t = pd.read_csv(tel)
    fig, ax = plt.subplots(figsize=(9, 4))
    for ph, g in t.groupby("phase"):
        ax.plot(g.ts - t.ts.min(), g.rss_gb, label=ph, lw=1)
    ax.set_xlabel("elapsed (s)")
    ax.set_ylabel("process RSS (GB)")
    ax.set_title("Memory governance telemetry (single-model residency)")
    ax.legend(fontsize=6, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "memory_telemetry.png", dpi=160)
    plt.close(fig)


def diagrams():
    """Editable architecture diagrams: PPTX shapes + SVG (code-drawn, non-AIGC)."""
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.enum.shapes import MSO_SHAPE
    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    def box(x, y, w, h, text, fill):
        sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        tf = sh.text_frame
        tf.text = text
        for p in tf.paragraphs:
            for r in p.runs:
                r.font.size = Pt(12)
        return sh

    def arrow(x1, y1, x2, y2):
        cn = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        cn.line.width = Pt(1.5)
        return cn

    from pptx.dml.color import RGBColor
    B = RGBColor(0x1F, 0x77, 0xB4)
    G = RGBColor(0x2C, 0xA0, 0x2C)
    O = RGBColor(0xFF, 0x7F, 0x0E)
    box(0.4, 0.6, 2.4, 1.0, "Input: medical image + question\n(SLAKE / VQA-RAD / MIMIC-CXR)", B)
    box(0.4, 2.2, 2.4, 1.0, "Agent-1 Quality\n(independent Qwen2.5-0.5B judge)", G)
    box(0.4, 3.8, 2.4, 1.0, "Agent-2 Conflict / grounding\n(logp img - logp lesion-noised)", G)
    box(3.4, 3.0, 2.4, 1.0, "Arbitration\nweight = w_q * w_g * conflict_factor", O)
    box(6.4, 3.0, 2.6, 1.0, "Agent-3 VLM trainee\nSmolVLM2-256M + LoRA\nweighted DPO", B)
    box(9.6, 3.0, 2.6, 1.0, "Answer + preference\noptimization loop", B)
    box(6.4, 0.6, 2.6, 1.0, "Preference pairs\n(chosen / rejected, MMedPO curation)", O)
    arrow(1.6, 1.6, 1.6, 2.2)
    arrow(1.6, 3.2, 1.6, 3.8)
    arrow(2.8, 4.3, 3.4, 3.5)
    arrow(2.8, 2.7, 3.4, 3.3)
    arrow(5.8, 3.5, 6.4, 3.5)
    arrow(7.7, 1.6, 7.7, 3.0)
    arrow(9.0, 3.5, 9.6, 3.5)
    prs.save(ROOT / "方案主图-可编辑.pptx")

    # SVG version (matplotlib, editable vector)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    nodes = {"input": (0.05, 0.8, "Image+Question\nSLAKE/VQA-RAD/MIMIC"),
             "q": (0.05, 0.5, "Agent-1 Quality\nindependent judge"),
             "c": (0.05, 0.2, "Agent-2 Conflict\nvisual grounding"),
             "arb": (0.4, 0.35, "Arbitration\nw=w_q*w_g*cf"),
             "vlm": (0.65, 0.35, "Agent-3 VLM\nweighted DPO"),
             "pref": (0.65, 0.8, "Preference pairs\nMMedPO curation")}
    for k, (x, y, t) in nodes.items():
        ax.add_patch(plt.Rectangle((x, y), 0.24, 0.14, fill=True,
                                   facecolor="#ddeeff" if k in ("input", "vlm") else "#e2f0d9",
                                   edgecolor="k"))
        ax.text(x + 0.12, y + 0.07, t, ha="center", va="center", fontsize=9)
    for a, b in [("input", "q"), ("q", "c"), ("q", "arb"), ("c", "arb"),
                 ("arb", "vlm"), ("pref", "vlm")]:
        x1, y1, _ = nodes[a]
        x2, y2, _ = nodes[b]
        ax.annotate("", xy=(x2 + 0.12, y2 + 0.14), xytext=(x1 + 0.12, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(FIG / "architecture_main.svg")
    fig.savefig(FIG / "architecture_main.png", dpi=160)
    plt.close(fig)
    print("diagrams ->", ROOT / "方案主图-可编辑.pptx", FIG / "architecture_main.svg")


if __name__ == "__main__":
    boxes()
    bubble()
    memory_plot()
    diagrams()
    print("figures ->", FIG)
