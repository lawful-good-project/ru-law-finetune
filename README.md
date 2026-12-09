# ru-law-finetune

[![Build and publish container image](https://github.com/lawful-good-project/ru-law-finetune/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/lawful-good-project/ru-law-finetune/actions/workflows/docker-publish.yml)

Образ: `ghcr.io/lawful-good-project/ru-law-finetune:latest` — публичный,
доступен анонимно. Актуальный digest печатается в логе сборки (шаг
`Image digest`) и на странице пакета в GHCR.

Дообучение **Qwen3-8B** на датасете **Norm Change RU** (какие нормы российского
законодательства будут изменены) и проверка на временном holdout после даты
отсечки. Всё в одном контейнере: зависимости, код обучения, оценка, слияние
адаптера и публикация результата на Hugging Face.

Лицензия: **GNU General Public License v3.0**.

## Инструкция для ИИ-агента

Полный исполняемый сценарий — [`AGENT_GUIDE.md`](AGENT_GUIDE.md): агент
проверяет окружение, обучает адаптер, запускает A/B-тест, принимает решение
по таблице «успех/неудача» и публикует результат.

## Что нужно

- Docker 24+ и NVIDIA Container Toolkit
- GPU с **24 ГБ VRAM** (комфортно) или **16 ГБ** (минимально: длина 1024, r=8)
- ~30 ГБ свободного диска под кэш модели и чекпоинты
- HF-токен — только если нужно публиковать результат

## Быстрый старт

```bash
docker run --rm --gpus all \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest train
```

Обучение с параметрами по умолчанию: 60 тыс. примеров, QLoRA 4-бит, 1 эпоха,
оценка на 3 тыс. примеров holdout. Результаты — в `./out/qwen3-8b-rulaw-lora`
(адаптер, `metrics.json`).

## Проверка конвейера за 5 минут

```bash
docker run --rm --gpus all \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest smoke
```

`smoke` обучает маленькую модель Qwen3-0.6B на 200 примерах — убедиться, что
GPU, драйверы, загрузка датасетов и оценка работают.

## Полный прогон с публикацией

```bash
export HF_TOKEN=...           # токен с правом записи в репозиторий модели
docker run --rm --gpus all -e HF_TOKEN \
  -e PUSH_TO_REPO=lawful-good-project/Qwen3-8B-RuLaw-predict \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest train \
  --max-samples 60000 --eval-samples 5000 --epochs 1 --push-to-repo \
  lawful-good-project/Qwen3-8B-RuLaw-predict
```

Слияние адаптера с базой (полные веса ~16 ГБ, нужен ≥24 ГБ RAM):

```bash
docker run --rm -e HF_TOKEN \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest merge \
  --adapter-dir /out/qwen3-8b-rulaw-lora \
  --push-to-repo lawful-good-project/Qwen3-8B-RuLaw-predict
```

## Команды

| Команда | Назначение |
|---|---|
| `train` | QLoRA-дообучение и автоматическая оценка на holdout |
| `eval` | оценка готового адаптера на проверочном наборе |
| `abtest` | A/B: базовая модель против дообученной на одном наборе |
| `merge` | слияние адаптера с базовой моделью |
| `smoke` | быстрый прогон на Qwen3-0.6B для проверки окружения |
| `shell` | оболочка внутри контейнера |

Полезные флаги `train`: `--max-samples`, `--epochs`, `--max-length`,
`--lora-r`, `--learning-rate`, `--eval-samples`, `--no-4bit`, `--allow-cpu`,
`--train-file`, `--holdout-file`.

## A/B-тест после обучения

Сразу после дообучения конвейер запускает сравнение на одном и том же срезе
проверочного набора (по умолчанию 3 тыс. норм):

- **A** — Qwen3-8B «из коробки», без адаптера;
- **B** — та же модель с дообученным LoRA-адаптером.

Обе модели получают идентичные промпты, порядок примеров и параметры генерации.
Считаются F1, precision, recall, accuracy, доля валидных JSON, F1 по типам
изменений, MAE срока правки. Дополнительно:

- **точный тест МакНемара** по парным ошибкам (B исправила / A исправила);
- **бутстреп разницы F1** (1000 ресэмплов, 95 % доверительный интервал);
- вывод: `B лучше A (значимо)` / `различие незначимо` / `B хуже A`.

Артефакты: `out/qwen3-8b-rulaw-lora/ab/ab_metrics.json` и `ab/ab_report.md`.

Перезапуск сравнения без обучения:

```bash
docker compose run --rm abtest
# или
docker run --rm --gpus all -v $PWD/out:/out -v $PWD/models:/models \
  ghcr.io/lawful-good-project/ru-law-finetune:latest abtest \
  --adapter-dir /out/qwen3-8b-rulaw-lora --out-dir /out/ab --max-samples 5000
```

Пропустить сравнение можно флагом `--skip-eval`, изменить размер среза —
`--eval-samples`.

## Схема дообучения

QLoRA (4-бит NF4 + LoRA r=16 alpha=32 на все линейные слои), chat-формат Qwen3
с отключённым режимом размышлений, ответ — строгий JSON. Одна эпоха на
стратифицированной подвыборке (по умолчанию 60 тыс. примеров при доле
положительных 33 %), lr 2e-4, cosine, warmup 3 %, длина 2048, батч 4 ×
накопление 4, `paged_adamw_8bit`, gradient checkpointing.

Оценка: доля валидных JSON, accuracy/precision/recall/F1 по `will_change`,
micro-F1 по типам изменений, MAE по сроку правки, сравнение с базовыми
предикторами (всегда «нет» и правило по возрасту документа).

## Данные

- `lawful-good-project/norm-change-ru-full` — 820 420 записей, train/val/test
- `lawful-good-project/norm-change-ru-holdout` — 413 459 записей после
  2025-06-30 (региональные и федеральные)

## Сборка образа

```bash
make build            # локальная сборка
make smoke            # проверка на GPU
```

Образ публикуется автоматически в GHCR при пуше в `main`
(`.github/workflows/docker-publish.yml`).

## Что проверено автоматически

Сборка запускает внутри готового образа:

1. `help` и импорт `torch, transformers, peft, trl, datasets, bitsandbytes`;
2. `train --help`, `eval --help`;
3. загрузку датасета с Hugging Face (`data.load_train(60)`);
4. полный путь обучения в режиме `--dry-run` на Qwen3-0.6B: токенизатор,
   модель, LoRA (10 092 544 обучаемых параметра), `SFTConfig`, `SFTTrainer`;
5. статистику A/B-теста на синтетических данных (`abtest --self-test`).

Фактическое дообучение 8B требует GPU и выполняется на стороне пользователя.

## Лицензия

GNU General Public License v3.0 — см. [LICENSE](LICENSE).
Базовая модель Qwen3-8B распространяется по Apache 2.0.
