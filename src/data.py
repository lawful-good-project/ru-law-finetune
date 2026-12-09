# SPDX-License-Identifier: GPL-3.0-or-later
"""Загрузка и подготовка датасетов Norm Change RU."""
from __future__ import annotations

import logging
from typing import Optional

import pandas as pd
from datasets import Dataset, load_dataset

from prompts import build_messages

log = logging.getLogger(__name__)

TRAIN_REPO = "lawful-good-project/norm-change-ru-full"
HOLDOUT_REPO = "lawful-good-project/norm-change-ru-holdout"

KEEP_COLUMNS = [
    "record_id", "segment", "snapshot_date", "horizon_months", "kind", "region",
    "level", "branch", "doc_date", "doc_number", "age_months", "editions",
    "edges_in_doc", "article_no", "point_no", "position", "siblings", "text",
    "char_len", "will_change", "first_change_date", "time_to_change_months",
    "change_types", "change_magnitude",
]


def _load_split(repo: str, split: str, local_path: Optional[str]) -> pd.DataFrame:
    if local_path:
        log.info("читаю локальный файл %s", local_path)
        df = pd.read_parquet(local_path)
    else:
        log.info("загружаю %s (split=%s) с Hugging Face", repo, split)
        ds = load_dataset(repo, split=split)
        df = ds.to_pandas()
    missing = [c for c in ("text", "will_change") if c not in df.columns]
    if missing:
        raise ValueError(f"в датасете нет колонок: {missing}")
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.len() >= 40].reset_index(drop=True)
    return df


def _stratified_sample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df
    # сохраняем долю положительных, стратифицируя по метке и уровню акта
    frac = max_rows / len(df)
    parts = []
    for _, group in df.groupby(["will_change", "level"], observed=True, dropna=False):
        take = max(1, int(round(len(group) * frac)))
        parts.append(group.sample(n=min(take, len(group)), random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return out


def load_train(max_rows: int = 60000, seed: int = 42,
               local_path: Optional[str] = None) -> pd.DataFrame:
    df = _load_split(TRAIN_REPO, "train", local_path)
    df = _stratified_sample(df, max_rows, seed)
    log.info("обучающих строк: %d, положительных %.1f %%",
             len(df), 100 * df["will_change"].mean())
    return df


def load_holdout(max_rows: int = 5000, seed: int = 7,
                 local_path: Optional[str] = None) -> pd.DataFrame:
    df = _load_split(HOLDOUT_REPO, "test", local_path)
    df = _stratified_sample(df, max_rows, seed)
    log.info("проверочных строк: %d, положительных %.1f %%",
             len(df), 100 * df["will_change"].mean())
    return df


def to_chat_dataset(df: pd.DataFrame, tokenizer, max_length: int,
                    horizon: int = 12) -> Dataset:
    """Собирает датасет с текстом в chat-формате Qwen3 (без режима размышлений)."""
    records = []
    for row in df.to_dict("records"):
        messages = build_messages(row, horizon=horizon, with_answer=True)
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
                enable_thinking=False,
            )
        except TypeError:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
        records.append({"text": text})
    ds = Dataset.from_list(records)
    return ds.filter(lambda x: 0 < len(x["text"]) <= max_length * 8)


def describe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "positive_rate": round(float(df["will_change"].mean()), 4),
        "regions": int(df["region"].nunique()) if "region" in df else None,
        "branches": int(df["branch"].nunique()) if "branch" in df else None,
        "segments": df["segment"].value_counts().to_dict() if "segment" in df else None,
    }
