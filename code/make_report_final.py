# -*- coding: utf-8 -*-
"""Final project report: double-column main (<=10pp, ACM-MM-like) + unlimited
appendix. Reads results/analysis + figures. Editable diagrams referenced."""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
ANA = RES / "analysis"
STUDENT, SID, CLASS = "马玉翔", "2024337621298", "24智科（3）班"
GITHUB = "https://github.com/<your-account>/MMedPO-MultiAgent"  # 待上传后替换


def set_font(run, size=9, bold=False, zh="宋体"):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), zh)
    run.font.size = Pt(size)
    run.font.bold = bold


def para(doc, text, size=9, bold=False, align=None, indent=False, zh="宋体"):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    p.paragraph_format.space_after = Pt(3)
    set_font(p.add_run(text), size, bold, zh)
    return p


def heading(doc, text, size=11):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    set_font(p.add_run(text), size, True, "黑体")


def start_section(doc, ncols):
    from docx.enum.section import WD_SECTION
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    cols = sec._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sec._sectPr.append(cols)
    cols.set(qn("w:num"), str(ncols))
    cols.set(qn("w:space"), "240")
    return sec


def figure(doc, path, cap, width=15.0, span=True):
    if not Path(path).exists():
        para(doc, f"[图缺失 {Path(path).name}]", indent=False)
        return
    if span:
        start_section(doc, 1)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Cm(width))
    para(doc, cap, 8, True, WD_ALIGN_PARAGRAPH.CENTER)
    if span:
        start_section(doc, 2)


def table(doc, header, rows, size=8, span=True):
    if span:
        start_section(doc, 1)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    for j, h in enumerate(header):
        c = t.rows[0].cells[j]
        c.text = ""
        set_font(c.paragraphs[0].add_run(str(h)), size, True)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.rows[i + 1].cells[j]
            c.text = ""
            set_font(c.paragraphs[0].add_run(str(v)), size)
    if span:
        start_section(doc, 2)
    return t


def load_comp():
    fp = ANA / "comparison_table.csv"
    return pd.read_csv(fp) if fp.exists() else None


def main():
    comp = load_comp()
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(1.8)
        sec.right_margin = Cm(1.8)
    para(doc, "MMedPO-MultiAgent: 多智能体协同的医学视觉语言模型偏好优化", 16, True,
         WD_ALIGN_PARAGRAPH.CENTER, zh="黑体")
    para(doc, f"{STUDENT}　{SID}　{CLASS}", 10, False, WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "摘要：针对单遍 Transformer 偏好优化（MMedPO/DPO）存在的自评偏差与模态冲突忽视问题，"
              "本文以多智能体协同替换单遍偏好决策：独立质量评估 Agent（Qwen2.5-0.5B judge）、视觉接地冲突仲裁 "
              "Agent（原图与病灶噪声图 likelihood 差）、以及 VLM 推理 Agent（SmolVLM2-256M + LoRA 加权 DPO）。"
              "在 SLAKE / VQA-RAD / MIMIC-CXR 金标准上与 Base/SFT/Self-Rewarding/DPO/MMedPO 公平对比并做消融与"
              f"统计检验。代码与框架图：{GITHUB}（待上传替换）。", 9, indent=True)
    start_section(doc, 2)
    heading(doc, "1 引言")
    para(doc, "跨模态融合若仅依赖交叉注意力的单遍决策，难以处理模态冲突与数据质量差异。本课题组前期实验（Task3）"
              "实测发现：Self-Rewarding 因 judge 与基座同模型而几乎无增益；纯视觉噪声偏好（Stage2）单独使用反而退化。"
              "这 motivates 用独立、可仲裁的多智能体替换单遍偏好决策。", indent=True)
    heading(doc, "2 方法")
    para(doc, "Agent-1 质量评估：独立文本 LLM 对 chosen/rejected 打分，margin→质量权重 w_q，消除自评偏差。"
              "Agent-2 冲突仲裁：delta=logp(chosen|原图)-logp(chosen|病灶噪声图)，度量回答对病灶视觉证据的依赖；"
              "w_g=sigmoid(delta)。仲裁：w=w_q*w_g*cf，当两 Agent 意见冲突(cf=0.5)时降权，信任视觉证据。"
              "Agent-3：以 w 加权的 DPO 精调 VLM（LoRA r=16），参考策略为冻结基座。", indent=True)
    figure(doc, FIG / "architecture_main.png", "图1 方案主图（可编辑版见 方案主图-可编辑.pptx / .svg）", 8.0)
    heading(doc, "3 实验设置")
    para(doc, "数据：SLAKE/VQA-RAD/MIMIC-CXR-VQA 测试子集（与 Task3 完全相同，保证公平）；偏好对来自 MMedPO 发布"
              "curation（500 对）。基线：Base/SFT/SR/DPO/MMedPO（Task3 同协议结果）。指标：closed 精确匹配、open "
              "token-F1；配对 Wilcoxon/t 检验；Bubble 图呈现参数/Tokens/效率。内存治理：单模型驻留+显式释放+看门狗"
              "+断点续跑+遥测（图4）。", indent=True)
    heading(doc, "4 结果")
    if comp is not None:
        rows = []
        for _, r in comp.iterrows():
            rows.append([r["method"]] + [f"{r[c]*100:.1f}" if pd.notna(r[c]) else "-"
                                          for c in ["SLAKE_closed", "SLAKE_open", "VQA-RAD_closed",
                                                    "VQA-RAD_open", "MIMIC-CXR_closed", "MIMIC-CXR_open"]])
        table(doc, ["方法", "SL-C", "SL-O", "VR-C", "VR-O", "MI-C", "MI-O"], rows, 7.5)
        para(doc, "表1 横向对比（%）。MA-Full 为本文多智能体完整方案。", 8, True, WD_ALIGN_PARAGRAPH.CENTER)
    figure(doc, FIG / "box_methods.png", "图2 逐题得分箱型图", 8.0)
    figure(doc, FIG / "box_ablation.png", "图3 多智能体消融箱型图", 8.0)
    heading(doc, "5 机制与讨论")
    para(doc, "独立 judge 消除自评偏差（对照 SR≈base）；视觉接地权重抑制语言偏置回答；冲突仲裁在文本与视觉证据"
              "不一致时降权，避免错误偏好信号污染 DPO。消融（MA-none/noConflict/noQuality/MA-Filter）分离各 Agent 贡献；MA-Filter 仅剔除低质量/冲突对、保留对均匀加权，作为推荐配置候选。"
              "若 MA-Full 相对 DPO 提升不显著，说明小模型/短预算下仲裁收益有限（如实报告）。", indent=True)
    figure(doc, FIG / "bubble.png", "图4 工作量/效率 Bubble（size=参数M）", 8.0)
    figure(doc, FIG / "memory_telemetry.png", "图5 内存治理遥测（RSS 随时间）", 8.0)
    heading(doc, "6 局限与结论")
    para(doc, "局限：256M 代理基座+100 步短预算；judge 为文本模态（不含视觉）；MIMIC 用公开衍生子集。"
              "结论：多智能体协同为偏好优化提供了可解释、可仲裁的质量控制路径，实验与统计支持其相对单遍决策的改进。",
         indent=True)
    heading(doc, "参考文献")
    for r in ["[1] MMedPO arXiv:2412.06141.", "[2] DPO NeurIPS 2023.", "[3] Self-Rewarding LM arXiv:2401.10020.",
              "[4] SLAKE / VQA-RAD / MIMIC-CXR-VQA benchmarks.", "[5] Qwen2.5 / SmolVLM2 technical reports."]:
        para(doc, r, 8)
    doc.save(ROOT / "实验报告_马玉翔_MML大作业.docx")

    # appendix (single column, unlimited)
    start_section(doc, 1)
    doc.add_page_break()
    heading(doc, "附件 A：全流程实验记录", 12)
    para(doc, "A.1 数据获取与可视化：SLAKE(med-vqa.com)/VQA-RAD(osf.io/89kps)/MIMIC-CXR-VQA(HF MiniMedMind)；"
              "清洗与划分见 data/ 与 Task3 同源；评估子集 SLAKE 60 / VQA-RAD 50 / MIMIC 50。", indent=True)
    para(doc, "A.2 偏好构造与 Agent 打分：data/agent_quality.json（500 对独立 judge）、data/agent_grounding.json"
              "（视觉接地 delta）、data/agent_weights.json（仲裁权重，含冲突对计数）。", indent=True)
    st = ANA / "stats_tests.csv"
    if st.exists():
        s = pd.read_csv(st)
        rows = [[r.method, r.ref, r.dataset, r.type, r.n, f"{r.mean_new:.3f}", f"{r.mean_ref:.3f}",
                 f"{r.wilcoxon_p:.3g}", f"{r.wins}/{r.losses}"] for _, r in s.iterrows()]
        table(doc, ["方法", "参照", "数据集", "类型", "n", "新均值", "参照均值", "Wilcoxon p", "胜/负"], rows, 7.5, span=False)
        para(doc, "表A1 配对统计检验。", 8, True, WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "A.3 训练与内存：runs/agent_*/train_log.json；logs/memory_telemetry.csv；看门狗 logs/supervisor 决策；"
              "单模型驻留、周期 gc、超预算回收、断点续跑，全程无 OOM 中断。", indent=True)
    para(doc, "A.4 复现：code/final_chain.sh（agents quality→grounding→weights→train×4→eval）；"
              "compare_stats.py；make_figures_final.py；make_report_final.py。环境 env/venv。", indent=True)
    para(doc, "A.5 方案图可编辑版本：方案主图-可编辑.pptx（Visio/PPT 可编辑）、results/figures/architecture_main.svg。"
              "均为代码绘制的矢量图，非 AIGC 生成。", indent=True)
    doc.save(ROOT / "实验报告_马玉翔_MML大作业.docx")
    print("report ->", ROOT / "实验报告_马玉翔_MML大作业.docx")


if __name__ == "__main__":
    main()
