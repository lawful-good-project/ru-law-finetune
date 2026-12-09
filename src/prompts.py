# SPDX-License-Identifier: GPL-3.0-or-later
"""Формирование промптов и целевых ответов для дообучения.

Задача: по фрагменту нормы и его контексту предсказать, будет ли норма
изменена в течение горизонта, и если да — какие изменения ожидаются.
Ответ модели — строгий JSON, что делает возможной автоматическую проверку.

GNU General Public License v3.0
"""
from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = (
    "Ты — аналитик российского законодательства. По фрагменту нормативного "
    "правового акта и его контексту ты оцениваешь вероятность изменения нормы "
    "в ближайшие {horizon} месяцев и описываешь ожидаемое изменение. "
    "Отвечай только одним JSON-объектом без пояснений и без markdown."
)

INSTRUCTION = (
    "Оцени, будет ли эта норма изменена в течение {horizon} месяцев.\n\n"
    "Документ: {kind}\n"
    "Уровень: {level}\n"
    "Регион: {region}\n"
    "Дата акта: {doc_date}, номер: {doc_number}\n"
    "Статья {article_no}, пункт {point_no} (позиция {position} из {siblings})\n"
    "Возраст документа на дату прогноза: {age_months} мес.\n"
    "Редакций документа: {editions}; правок в документе: {edges_in_doc}\n\n"
    "Текст нормы:\n{text}"
)

ANSWER_SCHEMA = (
    '{"will_change": true|false, "change_types": ["clarify"|"replace_value"|'
    '"restructure"|"indexation"|"repeal_norm"], "change_magnitude": '
    '"0-0.1"|"0.1-0.3"|"0.3-0.5"|"0.5-0.7"|"0.7-0.9"|"0.9-1.0"|null, '
    '"time_to_change_months": <int 1..12>|null}'
)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\r", " ")
    return " ".join(text.split())


def build_user(row: dict, horizon: int = 12) -> str:
    return INSTRUCTION.format(
        horizon=horizon,
        kind=_clean(row.get("kind")) or "не определён",
        level=_clean(row.get("level")) or "не определён",
        region=_clean(row.get("region")) or "не определён",
        doc_date=_clean(row.get("doc_date")),
        doc_number=_clean(row.get("doc_number")),
        article_no=_clean(row.get("article_no")) or "0",
        point_no=_clean(row.get("point_no")) or "0",
        position=row.get("position") or 0,
        siblings=row.get("siblings") or 0,
        age_months=row.get("age_months") or 0,
        editions=row.get("editions") or 0,
        edges_in_doc=row.get("edges_in_doc") or 0,
        text=_clean(row.get("text"))[:2000],
    )


def build_target(row: dict) -> str:
    positive = bool(row.get("will_change"))
    types = [t for t in _clean(row.get("change_types")).split(";") if t]
    magnitude = row.get("change_magnitude")
    months = row.get("time_to_change_months")
    payload = {
        "will_change": positive,
        "change_types": types if positive else [],
        "change_magnitude": (None if magnitude is None else str(magnitude))
        if positive else None,
        "time_to_change_months": (None if months is None else int(months))
        if positive else None,
    }
    return json.dumps(payload, ensure_ascii=False)


def build_messages(row: dict, horizon: int = 12, with_answer: bool = True):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(horizon=horizon)},
        {"role": "user", "content": build_user(row, horizon)},
    ]
    if with_answer:
        messages.append({"role": "assistant", "content": build_target(row)})
    return messages


def build_eval_prompt(row: dict, horizon: int = 12):
    """Сообщения без ответа + схема, которую нужно получить."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(horizon=horizon)},
        {"role": "user", "content": build_user(row, horizon)
         + "\n\nВерни JSON по схеме: " + ANSWER_SCHEMA},
    ]
    return messages


def parse_answer(text: str) -> dict:
    """Извлекает JSON из ответа модели; при неудаче возвращает пустой словарь."""
    if not text:
        return {}
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


NORMALIZE_TYPES = {
    "clarify": "clarify",
    "replace_value": "replace_value",
    "restructure": "restructure",
    "indexation": "indexation",
    "repeal_norm": "repeal_norm",
}


def normalize_types(values) -> list:
    result = []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return result
    for v in values:
        key = str(v).strip().lower()
        if key in NORMALIZE_TYPES and NORMALIZE_TYPES[key] not in result:
            result.append(NORMALIZE_TYPES[key])
    return result
