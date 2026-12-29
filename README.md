# MMedPO-MultiAgent: Multi-Agent Collaborative Preference Optimization for Medical Vision-Language Models

> MML-2026 course final project (open topic, Group 3). Upgrades MMedPO / MoMKD-style
> single-pass preference optimization with a **multi-agent collaboration** layer.
> Author: Ma Yuxiang (马玉翔), Student ID 2024337621298, Class 24 Zhike (3).

![framework](docs/framework.png)

## TL;DR
Single-pass Transformer preference decisions (DPO / MMedPO) suffer from **self-judge bias**
and **ignored modality conflicts**. We replace the single-pass decision with three agents:

| Agent | Role | Implementation |
|---|---|---|
| Agent-1 Quality | independent factual-quality scoring of chosen/rejected | Qwen2.5-0.5B-Instruct judge (≠ trainee) |
| Agent-2 Conflict | visual-grounding / modality-conflict arbitration | Δ = log p(chosen\|image) − log p(chosen\|lesion-noised image) |
| Agent-3 VLM | weighted-DPO fine-tuning of the trainee | SmolVLM2-256M + LoRA (r=16) |

Arbitration weight `w = w_q · w_g · c_f` (conflict down-weight `c_f=0.7`), normalized to mean 1
to preserve total gradient signal. Loss: `L = −w · log σ(β[(log p_c − log p_c^ref) − (log p_r − log p_r^ref)])`.

## Benchmarks & fair comparison
Same eval subsets and protocol as our Task3 baselines: **SLAKE**, **VQA-RAD**, **MIMIC-CXR-VQA**
(public derived subset). Baselines: Base / +SFT / +Self-Rewarding / +DPO / +MMedPO.

| Method | SL-C | SL-O | VR-C | VR-O | MI-C | MI-O |
|---|---|---|---|---|---|---|
| Base (SmolVLM2) | 10.0 | 10.4 | 46.7 | 11.3 | 4.0 | 6.7 |
| +SFT | 26.7 | 26.7 | 70.0 | 15.7 | 52.0 | 5.1 |
| +Self-Rewarding | 10.0 | 12.8 | 43.3 | 12.3 | 4.0 | 6.7 |
| +DPO | 40.0 | 29.1 | 66.7 | 22.8 | 64.0 | 15.2 |
| +MMedPO | 36.7 | 29.1 | 66.7 | 22.8 | 60.0 | 14.7 |
| **MA-Full (ours)** | 33.3 | **29.9** | **70.0** | 16.0 | 28.0 | 7.8 |
| MA-noQuality | 33.3 | 29.1 | 70.0 | 22.8 | 56.0 | 14.6 |
| MA-noConflict | 33.3 | 29.9 | 66.7 | 22.6 | 60.0 | 14.6 |
| MA-none (=DPO) | 40.0 | 29.1 | 66.7 | 22.8 | 64.0 | 15.2 |
| MA-Filter | 26.7 | 29.9 | 66.7 | 16.0 | 28.0 | 8.0 |

**Honest finding:** multi-agent curation improves VQA-RAD closed (70.0 vs 66.7) and SLAKE
open-F1 (29.9 vs 29.1) but degrades SLAKE closed and MIMIC under a 256M / 100-step budget:
weighting/filtering shifts the training distribution and reduces effective samples. We report
this mixed/negative result with full ablations, paired Wilcoxon/t tests, and mechanism analysis
(see `report/` and `results/analysis/`).

## Memory governance (no OOM, no slowdown)
Single-model residency + explicit release (gc / MPS / malloc relief), pre-load headroom check,
periodic gc, batch=1 with bounded sequence, a **watchdog supervisor** (kill+retry if child
RSS>8GB or stalls>600s), phase checkpoint/resume, and full telemetry
(`logs/memory_telemetry.csv`, plot in `results/figures/memory_telemetry.png`).
Measured RSS peak <4GB, swap flat; no OOM interruption.

## Repository layout
```
code/        agents, weighted-DPO training, eval, stats, figures, memory guard, watchdog, pipeline
data/        eval subsets, preference pairs, agent scores/weights, lesion-noised images
results/     per-method predictions, summaries, analysis tables, figures, Task3 baselines
runs/        LoRA adapters + training logs (agent_full/noq/noc/none/filter)
models/      base-model configs (weights downloaded separately, see below)
report/      experiment report (docx), proposal draft, editable framework diagram (pptx/svg)
docs/        framework figure (png/svg)
```

## Reproduce
```bash
# env: python>=3.12, torch, transformers, peft, psutil, python-pptx, scipy, pandas, matplotlib
cd code
bash final_chain.sh        # quality -> grounding -> weights -> train x4 -> eval (watchdog-wrapped)
python compare_stats.py
python make_figures_final.py
```
Base weights (not shipped): SmolVLM2-256M-Instruct and Qwen2.5-0.5B-Instruct from HuggingFace;
place under `models/`. Datasets: SLAKE (med-vqa.com/slake), VQA-RAD (osf.io/89kps),
MIMIC-CXR-VQA (HF MiniMedMind/MIMIC-CXR-VQA).

## Editable framework diagram
`report/方案主图-可编辑.pptx` (open in Visio/PowerPoint) and `docs/framework.svg`.
Code-drawn vector graphics, **not AIGC-generated**.

## Citation
If you use this code, please cite the course project and the underlying works:
MMedPO (arXiv:2412.06141), DPO (NeurIPS 2023), Self-Rewarding LM (arXiv:2401.10020).

## License
MIT (code). Datasets follow their original licenses.
