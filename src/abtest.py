# SPDX-License-Identifier: GPL-3.0-or-later
"""Сравнение «из коробки» и дообученной модели на проверочном наборе (A/B).

Обе модели получают один и тот же набор норм и одинаковый промпт; считаются
метрики, парное сравнение по каждому примеру, тест МакНемара и бутстреп-доверите
льный интервал для разницы F1. Результат — JSON и markdown-отчёт.
"""
from __future__ import annotations

import gc
import json
import logging
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch

import data
from evaluate_model import compute_metrics, load_model, predict

log = logging.getLogger("abtest")


def _f1_from_bools(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    if tp == 0:
        return 0.0
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return 2 * precision * recall / max(precision + recall, 1e-9)


def mcnemar(y_correct_a: np.ndarray, y_correct_b: np.ndarray) -> dict:
    """Точный тест МакНемара (биномиальный) для парных ошибок."""
    b = int((~y_correct_a & y_correct_b).sum())   # A ошиблась, B права
    c = int((y_correct_a & ~y_correct_b).sum())   # A права, B ошиблась
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0}
    k = min(b, c)
    # двусторонний точный биномиальный тест при p=0.5
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    p = min(1.0, 2 * tail)
    return {"b": b, "c": c, "p_value": round(p, 6)}


def bootstrap_f1_diff(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray,
                      rounds: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = np.empty(rounds)
    for i in range(rounds):
        idx = rng.integers(0, n, n)
        diffs[i] = (_f1_from_bools(y_true[idx], pred_b[idx])
                    - _f1_from_bools(y_true[idx], pred_a[idx]))
    return {
        "mean": round(float(diffs.mean()), 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
    }


def compare(rows, preds_a, preds_b) -> dict:
    y_true = np.array([bool(r["will_change"]) for r in rows])
    pred_a = np.array([bool(p.get("will_change")) for p in preds_a])
    pred_b = np.array([bool(p.get("will_change")) for p in preds_b])

    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    mc = mcnemar(correct_a, correct_b)
    boot = bootstrap_f1_diff(y_true, pred_a, pred_b)

    f1_a = _f1_from_bools(y_true, pred_a)
    f1_b = _f1_from_bools(y_true, pred_b)
    delta = f1_b - f1_a
    significant = mc["p_value"] < 0.05 and boot["ci_low"] > 0
    verdict = ("B лучше A (значимо)" if significant
               else "B хуже A" if delta < 0
               else "различие незначимо")
    return {
        "f1_a": round(float(f1_a), 4),
        "f1_b": round(float(f1_b), 4),
        "f1_delta": round(float(delta), 4),
        "mcnemar": mc,
        "bootstrap_f1_delta": boot,
        "verdict": verdict,
        "significant": bool(significant),
        "wins_b": int((~correct_a & correct_b).sum()),
        "wins_a": int((correct_a & ~correct_b).sum()),
        "both_correct": int((correct_a & correct_b).sum()),
        "both_wrong": int((~correct_a & ~correct_b).sum()),
    }


def _markdown(report: dict) -> str:
    a, b, cmp_ = report["a"], report["b"], report["comparison"]
    lines = [
        "# A/B-тест: модель «из коробки» против дообученной",
        "",
        f"Проверочный набор: `{report['holdout']}`, примеров: **{report['rows']}**.",
        "",
        "| Метрика | A: из коробки | B: дообученная | Разница |",
        "|---|---|---|---|",
        f"| F1 | {a['f1']:.4f} | {b['f1']:.4f} | {cmp_['f1_delta']:+.4f} |",
        f"| Precision | {a['precision']:.4f} | {b['precision']:.4f} | "
        f"{b['precision'] - a['precision']:+.4f} |",
        f"| Recall | {a['recall']:.4f} | {b['recall']:.4f} | "
        f"{b['recall'] - a['recall']:+.4f} |",
        f"| Accuracy | {a['accuracy']:.4f} | {b['accuracy']:.4f} | "
        f"{b['accuracy'] - a['accuracy']:+.4f} |",
        f"| Валидный JSON | {a['parse_rate']:.4f} | {b['parse_rate']:.4f} | — |",
        f"| F1 типов изменений | {a['change_types_micro_f1']:.4f} | "
        f"{b['change_types_micro_f1']:.4f} | — |",
        "",
        f"**Тест МакНемара:** B исправила {cmp_['wins_b']} случаев, A — "
        f"{cmp_['wins_a']}, p = {cmp_['mcnemar']['p_value']:.4g}.",
        "",
        f"**Бутстреп разницы F1:** {cmp_['bootstrap_f1_delta']['mean']:+.4f} "
        f"(95 % ДИ {cmp_['bootstrap_f1_delta']['ci_low']:+.4f} … "
        f"{cmp_['bootstrap_f1_delta']['ci_high']:+.4f}).",
        "",
        f"**Вывод:** {cmp_['verdict']}.",
    ]
    return "\n".join(lines) + "\n"


def run_ab_test(base_model: str, adapter_dir: Optional[str], max_samples: int = 2000,
                max_length: int = 2048, holdout_file: Optional[str] = None,
                seed: int = 7, batch_size: int = 4,
                out_dir: Optional[str] = None) -> dict:
    df = data.load_holdout(max_samples, seed, holdout_file)
    rows = df.to_dict("records")
    log.info("A/B на %d примерах, положительных %.1f %%",
             len(rows), 100 * df["will_change"].mean())

    log.info("A: базовая модель без адаптера")
    model, tok = load_model(base_model, None)
    preds_a, _ = predict(model, tok, rows, max_length, batch_size)
    metrics_a = compute_metrics(rows, preds_a)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log.info("B: базовая модель + адаптер")
    model, tok = load_model(base_model, adapter_dir)
    preds_b, _ = predict(model, tok, rows, max_length, batch_size)
    metrics_b = compute_metrics(rows, preds_b)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    comparison = compare(rows, preds_a, preds_b)
    report = {
        "a": metrics_a,
        "b": metrics_b,
        "comparison": comparison,
        "rows": len(rows),
        "holdout": holdout_file or data.HOLDOUT_REPO,
        "max_samples": max_samples,
        "seed": seed,
    }
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ab_metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        (out / "ab_report.md").write_text(_markdown(report), encoding="utf-8")
        log.info("отчёт A/B: %s", out / "ab_report.md")
    return report


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--adapter-dir", default="/out/qwen3-8b-rulaw-lora")
    p.add_argument("--max-samples", type=int, default=2000)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--holdout-file", default=None)
    p.add_argument("--out-dir", default="/out/ab")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--self-test", action="store_true",
                   help="проверить статистику на синтетических данных")
    a = p.parse_args()
    if a.self_test:
        import numpy as np
        rng = np.random.default_rng(0)
        rows = [{"will_change": bool(x)} for x in rng.integers(0, 2, 400)]
        y = np.array([r["will_change"] for r in rows])
        pred_a = np.zeros(len(y), dtype=bool)
        pred_b = y.copy()
        flip = rng.choice(len(y), size=40, replace=False)
        pred_b[flip] = ~pred_b[flip]
        cmp_ = compare(rows, [{"will_change": bool(v)} for v in pred_a],
                       [{"will_change": bool(v)} for v in pred_b])
        print(json.dumps(cmp_, ensure_ascii=False, indent=2))
        assert cmp_["f1_delta"] > 0, "B должна быть лучше A"
        assert cmp_["significant"], "различие должно быть значимым"
        print("SELF-TEST OK")
        return
    report = run_ab_test(a.model, a.adapter_dir, a.max_samples, a.max_length,
                         a.holdout_file, out_dir=a.out_dir,
                         batch_size=a.batch_size)
    print(json.dumps(report["comparison"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
