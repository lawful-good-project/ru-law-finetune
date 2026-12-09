# SPDX-License-Identifier: GPL-3.0-or-later
"""Оценка модели на проверочном наборе после даты отсечки.

Модуль даёт переиспользуемые функции: загрузку модели (с адаптером и без),
генерацию ответов и подсчёт метрик. Их использует и обычная оценка, и A/B-тест.

GNU General Public License v3.0
"""
from __future__ import annotations

import json
import logging
from typing import Optional

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import data
from prompts import build_eval_prompt, normalize_types, parse_answer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("evaluate")


def load_model(base_model: str, adapter_dir: Optional[str] = None):
    """Загружает базовую модель (4-бит на GPU) и, если задан, адаптер."""
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if adapter_dir:
        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    tok = AutoTokenizer.from_pretrained(
        adapter_dir or base_model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok


def predict(model, tok, rows, max_length: int = 2048, batch_size: int = 4,
            max_new_tokens: int = 96):
    """Генерирует ответы и возвращает (разобранные словари, сырые тексты)."""
    parsed, raw = [], []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        texts = []
        for row in chunk:
            messages = build_eval_prompt(row)
            try:
                t = tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
            except TypeError:
                t = tok.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True)
            texts.append(t)
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=max_length).to(model.device)
        with torch.no_grad():
            generated = model.generate(**enc, max_new_tokens=max_new_tokens,
                                       do_sample=False,
                                       pad_token_id=tok.pad_token_id)
        new_tokens = generated[:, enc["input_ids"].shape[1]:]
        for ids in new_tokens:
            text = tok.decode(ids, skip_special_tokens=True)
            raw.append(text)
            parsed.append(parse_answer(text))
        if (start // batch_size) % 20 == 0:
            log.info("сгенерировано %d / %d", min(start + batch_size, len(rows)),
                     len(rows))
    return parsed, raw


def _f1(tp: int, fp: int, fn: int) -> float:
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def compute_metrics(rows, parsed) -> dict:
    """Метрики по уже разобранным ответам модели."""
    y_true = np.array([bool(r["will_change"]) for r in rows])
    y_pred = np.array([bool(p.get("will_change")) for p in parsed])
    n = max(len(y_true), 1)
    parse_rate = float(np.mean([bool(p) for p in parsed]))

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    metrics = {
        "rows": int(n),
        "positive_rate_true": round(float(y_true.mean()), 4),
        "positive_rate_pred": round(float(y_pred.mean()), 4),
        "parse_rate": round(parse_rate, 4),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(_f1(tp, fp, fn), 4),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
    metrics["baseline_all_negative"] = {
        "accuracy": round(1 - float(y_true.mean()), 4), "f1": 0.0}
    age = np.array([float(r.get("age_months") or 0) for r in rows])
    rule = age > 24
    metrics["baseline_age_rule"] = {
        "accuracy": round(float((rule == y_true).mean()), 4),
        "f1": round(_f1(int(((y_true == 1) & rule).sum()),
                        int(((y_true == 0) & rule).sum()),
                        int(((y_true == 1) & ~rule).sum())), 4),
    }

    tp_t = fp_t = fn_t = 0
    month_errors = []
    for row, pred in zip(rows, parsed):
        if not bool(row["will_change"]):
            continue
        true_types = set(normalize_types(str(row.get("change_types") or "").split(";")))
        pred_types = set(normalize_types(pred.get("change_types")))
        tp_t += len(true_types & pred_types)
        fp_t += len(pred_types - true_types)
        fn_t += len(true_types - pred_types)
        months = pred.get("time_to_change_months")
        true_months = row.get("time_to_change_months")
        if isinstance(months, (int, float)) and true_months is not None:
            month_errors.append(abs(float(months) - float(true_months)))
    metrics["change_types_micro_f1"] = round(_f1(tp_t, fp_t, fn_t), 4)
    metrics["time_to_change_mae"] = (round(float(np.mean(month_errors)), 2)
                                     if month_errors else None)
    return metrics


def evaluate(base_model: str, adapter_dir: Optional[str] = None,
             max_samples: int = 3000, max_length: int = 2048,
             holdout_file: Optional[str] = None, seed: int = 7,
             batch_size: int = 4) -> dict:
    df = data.load_holdout(max_samples, seed, holdout_file)
    rows = df.to_dict("records")
    model, tok = load_model(base_model, adapter_dir)
    parsed, raw = predict(model, tok, rows, max_length, batch_size)
    metrics = compute_metrics(rows, parsed)
    metrics["holdout"] = data.describe(df)
    metrics["samples"] = [
        {"text": r["text"][:200], "true": bool(r["will_change"]), "answer": a[:300]}
        for r, a in zip(rows[:5], raw[:5])
    ]
    return metrics


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--adapter-dir", default=None)
    p.add_argument("--max-samples", type=int, default=3000)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--holdout-file", default=None)
    p.add_argument("--out", default="/out/metrics.json")
    a = p.parse_args()
    m = evaluate(a.model, a.adapter_dir, a.max_samples, a.max_length,
                 a.holdout_file)
    print(json.dumps(m, ensure_ascii=False, indent=2))
    if a.out:
        from pathlib import Path
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(m, ensure_ascii=False, indent=2),
                               encoding="utf-8")


if __name__ == "__main__":
    main()
