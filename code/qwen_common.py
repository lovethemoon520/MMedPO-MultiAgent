# -*- coding: utf-8 -*-
"""Task3 (MMedPO) shared utilities: Qwen2.5-VL-3B base + VQA scoring.

The assignment encourages substituting the foreign LLaVA-Med backbone with a
Qwen-family model; we use Qwen2.5-VL-3B-Instruct (fits the 16 GB workstation).
Scoring follows MMedPO/eval/eval_vqa.py conventions: closed = normalized exact
match (yes/no included), open = token-level F1.
"""
import json
import os
import re
import string
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT.parent / "models/Qwen2.5-VL-3B-Instruct"
SMOL_PATH = ROOT.parent / "models/SmolVLM2-256M-Instruct"


def model_path(name=None):
    name = name or os.environ.get("MMEDPO_MODEL", "smolvlm")
    return SMOL_PATH if name == "smolvlm" else MODEL_PATH

_ARTICLES = {"a", "an", "the"}
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_word(s):
    s = str(s).lower().strip()
    s = s.translate(_PUNCT)
    toks = [t for t in s.split() if t not in _ARTICLES]
    return " ".join(toks)


def closed_hit(pred, gt):
    p, g = normalize_word(pred), normalize_word(gt)
    if p == g:
        return 1
    yn = {"yes": "yes", "no": "no"}
    pw = p.split()[0] if p else ""
    gw = g.split()[0] if g else ""
    if gw in yn and pw in yn:
        return int(pw == gw)
    return 0


def open_f1(pred, gt):
    p = set(normalize_word(pred).split())
    g = set(normalize_word(gt).split())
    if not p or not g:
        return float(p == g)
    inter = len(p & g)
    if inter == 0:
        return 0.0
    prec, rec = inter / len(p), inter / len(g)
    return 2 * prec * rec / (prec + rec)


def load_model(device=None, adapter=None, dtype=None, attn="eager", model=None):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    path = model_path(model)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float16 if device == "mps" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        str(path), torch_dtype=dtype, device_map=device,
        attn_implementation=attn, low_cpu_mem_usage=True)
    processor = AutoProcessor.from_pretrained(str(path))
    ip = getattr(processor, "image_processor", None)
    if ip is not None and type(processor).__name__ == "SmolVLMProcessor":
        if hasattr(ip, "do_image_splitting"):
            ip.do_image_splitting = False
        if hasattr(ip, "size") and hasattr(ip.size, "longest_edge"):
            ip.size.longest_edge = 512
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
        model = model.merge_and_unload()
    model.eval()
    return model, processor, device


def ok_image(p):
    try:
        import os
        if os.path.getsize(p) < 1000:
            return False
        with Image.open(p) as im:
            im.load()
        return True
    except Exception:
        return False


def _fix_image_tokens(processor, inputs):
    """[compat] SmolVLM2 processor mis-counts image placeholders; align to the
    vision tower output (64 tokens per 512px tile)."""
    if type(processor).__name__ != "SmolVLMProcessor" or "pixel_values" not in inputs:
        return inputs
    tiles = inputs["pixel_values"].shape[1]
    need = tiles * 64
    tid = processor.image_token_id
    ids = inputs["input_ids"][0]
    mask = ids == tid
    have = int(mask.sum())
    if have == need:
        return inputs
    pos = mask.nonzero().flatten()
    first, last = int(pos[0]), int(pos[-1])
    new = torch.cat([ids[:first], torch.full((need,), tid, dtype=ids.dtype), ids[last + 1:]])
    inputs["input_ids"] = new.unsqueeze(0)
    if "attention_mask" in inputs:
        am = inputs["attention_mask"][0]
        inputs["attention_mask"] = torch.cat([am[:first], torch.ones(need, dtype=am.dtype), am[last + 1:]]).unsqueeze(0)
    return inputs


def build_inputs(processor, image_path, question, response=None, device="cpu"):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((512, 512))
    content = [{"type": "image"}, {"type": "text", "text": question}]
    messages = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if response is None:
        inputs = processor(text=[prompt], images=[img], return_tensors="pt", padding=True)
        inputs = _fix_image_tokens(processor, inputs)
        return inputs.to(device), None
    full = prompt + response
    inputs = processor(text=[full], images=[img], return_tensors="pt", padding=True)
    inputs = _fix_image_tokens(processor, inputs)
    prompt_inputs = processor(text=[prompt], images=[img], return_tensors="pt", padding=True)
    prompt_inputs = _fix_image_tokens(processor, prompt_inputs)
    plen = prompt_inputs["input_ids"].shape[1]
    return inputs.to(device), plen


@torch.no_grad()
def ask(model, processor, device, image_path, question, max_new_tokens=24):
    inputs, _ = build_inputs(processor, image_path, question, None, device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=processor.tokenizer.eos_token_id)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


def response_logps(model, processor, device, image_path, question, response):
    inputs, plen = build_inputs(processor, image_path, question, response, device)
    ids = inputs["input_ids"]
    logits = model(**inputs).logits[0]           # (L, V)
    if device == "mps":
        torch.mps.synchronize()
    logp = torch.log_softmax(logits.float(), dim=-1)
    tgt = ids[0, plen:]
    lp = logp[plen - 1:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)
    if device == "mps":
        torch.mps.synchronize()
    return lp.sum()
