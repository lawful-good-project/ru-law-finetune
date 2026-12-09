---
language:
- ru
license: gpl-3.0
license_name: gpl-3.0
base_model: Qwen/Qwen3-8B
library_name: peft
tags:
- legal
- law
- russian
- lora
- qlora
- amendment-forecast
- qwen3
datasets:
- lawful-good-project/norm-change-ru-full
- lawful-good-project/norm-change-ru-holdout
---

# Qwen3-8B-RuLaw-predict

Адаптер (QLoRA) к модели [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B),
дообученный предсказывать, какие нормы российского законодательства будут
изменены в течение 12 месяцев, и описывать ожидаемое изменение.

Лицензия: **GNU General Public License v3.0**.

## Что делает модель

На входе — фрагмент нормы и контекст (вид акта, уровень, регион, дата, возраст
документа, число редакций и правок). На выходе — строгий JSON:

```json
{"will_change": true, "change_types": ["clarify"],
 "change_magnitude": "0.1-0.3", "time_to_change_months": 7}
```

## Как обучалась

| Параметр | Значение |
|---|---|
| База | Qwen/Qwen3-8B |
| Метод | QLoRA: 4-бит NF4 (double quant), bf16-вычисления |
| LoRA | r=16, alpha=32, dropout=0.05, все линейные слои |
| Данные | `lawful-good-project/norm-change-ru-full` (train) |
| Длина контекста | 2048 токенов |
| Оптимизатор | paged_adamw_8bit, lr 2e-4, cosine, warmup 3% |
| Эпох | 1 |
| Формат | chat-шаблон Qwen3, `enable_thinking=False`, ответ — JSON |

Проверка — на `lawful-good-project/norm-change-ru-holdout`: нормы в состоянии
на 2025-06-30 и правки в окне до 2026-06-30, то есть строго после обучающего
периода.

## Использование

```python
import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base = "Qwen/Qwen3-8B"
adapter = "lawful-good-project/Qwen3-8B-RuLaw-predict"

tok = AutoTokenizer.from_pretrained(adapter, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base, device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
model = PeftModel.from_pretrained(model, adapter).eval()

messages = [
    {"role": "system", "content": "Ты — аналитик российского законодательства. "
     "Отвечай только JSON."},
    {"role": "user", "content": "Оцени, будет ли норма изменена в течение "
     "12 месяцев.\n\nТекст нормы:\n<фрагмент нормы>"},
]
text = tok.apply_chat_template(messages, tokenize=False,
                               add_generation_prompt=True,
                               enable_thinking=False)
ids = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**ids, max_new_tokens=96, do_sample=False)
print(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Метрики и A/B-тест

После дообучения конвейер автоматически сравнивает базовую модель и адаптер на
одном срезе проверочного набора: F1, precision, recall, accuracy, доля
валидных JSON, F1 по типам изменений, MAE срока правки, точный тест МакНемара
и бутстреп-интервал разницы F1. Отчёты: `ab_metrics.json`, `ab_report.md`,
`metrics.json`.

## Ограничения

- REgional and federal acts; качество меток — silver (правила по весу правки).
- Модель не заменяет юридическую экспертизу.
- Горизонт фиксирован: 12 месяцев, дата отсечки обучения — 2023-12-30.

## Лицензия

GNU General Public License v3.0 (`GPL-3.0-or-later`). Базовая модель Qwen3-8B
распространяется на условиях Apache 2.0; условия обеих лицензий применяются
к соответствующим частям.
