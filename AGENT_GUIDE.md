# Инструкция для ИИ-агента: полный прогон дообучения и проверки

Этот файл — исполняемая инструкция. Агент выполняет шаги по порядку, проверяет
критерии успеха после каждого шага и останавливается, если критерий не выполнен.
Ничего не выдумывать: все пути, имена репозиториев и команды приведены явно.

Лицензия всех материалов — **GNU General Public License v3.0**.

---

## 0. Что дано и что нужно получить

| Объект | Значение |
|---|---|
| Контейнер | `ghcr.io/lawful-good-project/ru-law-finetune:latest` |
| Базовая модель | `Qwen/Qwen3-8B` |
| Обучающий датасет | `lawful-good-project/norm-change-ru-full` (964 459 записей) |
| Проверочный датасет | `lawful-good-project/norm-change-ru-holdout` (413 459 записей) |
| Репозиторий модели | `lawful-good-project/Qwen3-8B-RuLaw-predict` |
| Исходный код | `https://github.com/lawful-good-project/ru-law-finetune` |

Итог работы агента:
1. обучен LoRA-адаптер;
2. выполнен A/B-тест «базовая модель против дообученной» на проверочном наборе;
3. адаптер (и по запросу полная модель) опубликованы в HF;
4. агент отчитался числами, а не словами «всё хорошо».

**Токены.** HF-токен передаётся только через переменную окружения `HF_TOKEN`.
Запрещено: записывать токен в файлы, в Dockerfile, в команды `git`, в отчёт,
в аргументы `docker run` в открытом виде. Если токена нет — выполнять шаги 1–6
и пропустить публикацию (шаг 7), явно сообщив об этом.

---

## 1. Проверить окружение

```bash
docker --version
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h .
```

Критерии:
- Docker 24+ — иначе стоп.
- GPU с памятью ≥ 16 ГБ. При 16–20 ГБ использовать `--per-device-batch 1
  --grad-accum 16 --max-length 1024 --lora-r 8`.
- Свободно ≥ 40 ГБ диска (модель 16 ГБ + кэш + чекпоинты).

Если GPU нет — разрешён только `smoke` на CPU с моделью `Qwen/Qwen3-0.6B`.
Реальное обучение 8B без GPU не запускать, сообщить о невозможности.

---

## 2. Получить образ

```bash
docker pull ghcr.io/lawful-good-project/ru-law-finetune:latest
docker run --rm ghcr.io/lawful-good-project/ru-law-finetune:latest help
```

Критерий: в выводе есть команды `train`, `eval`, `abtest`, `merge`, `smoke`,
`shell`.

---

## 3. Проверить конвейер (обязательно перед обучением)

```bash
mkdir -p out models
docker run --rm --gpus all \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest smoke
```

Критерий: процесс завершился с кодом 0, в `out/smoke/` появились файлы
адаптера, в логе есть строка `RESULT {...}`.

При ошибке — раздел «Диагностика» в конце. Не переходить к шагу 4, пока smoke
не прошёл.

---

## 4. Запустить дообучение

Параметры по умолчанию рассчитаны на GPU 24 ГБ:

```bash
docker run --rm --gpus all \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  -e HF_TOKEN \
  -e PUSH_TO_REPO=lawful-good-project/Qwen3-8B-RuLaw-predict \
  ghcr.io/lawful-good-project/ru-law-finetune:latest train \
  --max-samples 60000 --eval-samples 3000 --epochs 1 --push-to-repo \
  lawful-good-project/Qwen3-8B-RuLaw-predict
```

Что произойдёт автоматически:
1. загрузка датасета `norm-change-ru-full` (split `train`);
2. QLoRA: 4-бит NF4, LoRA r=16, все линейные слои;
3. 1 эпоха, lr 2e-4, длина 2048, батч 4 × накопление 4;
4. сохранение адаптера в `out/qwen3-8b-rulaw-lora`;
5. **A/B-тест** на 3 000 нормах из `norm-change-ru-holdout`;
6. публикация адаптера (если задан `PUSH_TO_REPO` и `HF_TOKEN`).

Критерии:
- код возврата 0;
- существует `out/qwen3-8b-rulaw-lora/adapter_model.safetensors`;
- существует `out/qwen3-8b-rulaw-lora/ab/ab_report.md`;
- в логе есть строка `A/B: F1 база … → дообученная …`.

Долгий прогон (часы) — норма. Агент не должен прерывать процесс по таймауту
меньше 6 часов.

---

## 5. Прочитать A/B-отчёт

Файл: `out/qwen3-8b-rulaw-lora/ab/ab_report.md`.
Машинная версия: `out/qwen3-8b-rulaw-lora/ab/ab_metrics.json`.

Поля, на которые смотреть:

| Поле | Смысл |
|---|---|
| `comparison.f1_a` / `f1_b` | F1 базовой (A) и дообученной (B) модели |
| `comparison.f1_delta` | разница F1 (B − A) |
| `comparison.mcnemar.p_value` | точный тест МакНемара по парным ошибкам |
| `comparison.bootstrap_f1_delta` | 95 % доверительный интервал разницы F1 |
| `comparison.verdict` | текстовый вывод |

### Правила решения

| Условие | Решение агента |
|---|---|
| `f1_delta > 0` и `p_value < 0.05` и `ci_low > 0` | успех, публиковать |
| `f1_delta > 0`, но `p_value ≥ 0.05` | не публиковать как улучшение; увеличить данные (`--max-samples 120000`), повторить шаг 4 |
| `f1_delta ≤ 0` | неудача; не публиковать; сообщить числа и вероятные причины |

Агент обязан привести в отчёте фактические числа A и B, а не формулировку
«модель стала лучше».

---

## 6. Повторный A/B без обучения (если нужно)

```bash
docker compose run --rm abtest
# или
docker run --rm --gpus all \
  -v "$PWD/out:/out" -v "$PWD/models:/models" \
  ghcr.io/lawful-good-project/ru-law-finetune:latest abtest \
  --adapter-dir /out/qwen3-8b-rulaw-lora --out-dir /out/ab --max-samples 5000
```

Критерий: в `out/ab/ab_metrics.json` те же поля, что в шаге 5.

---

## 7. Публикация (только при успешном A/B)

Требуется `HF_TOKEN` с правом записи в `lawful-good-project/Qwen3-8B-RuLaw-predict`.

Адаптер уже публикуется на шаге 4. Полная модель (слияние, ~16 ГБ, нужно ≥ 24 ГБ RAM):

```bash
docker run --rm \
  -v "$PWD/out:/out" -v "$PWD/models:/models" -e HF_TOKEN \
  ghcr.io/lawful-good-project/ru-law-finetune:latest merge \
  --adapter-dir /out/qwen3-8b-rulaw-lora \
  --out /out/merged \
  --push-to-repo lawful-good-project/Qwen3-8B-RuLaw-predict
```

Критерии:
- `out/merged/config.json` существует;
- `out/merged/model-*.safetensors` существует;
- в HF-репозитории появились файлы модели.

---

## 8. Проверить результат

```bash
# файлы адаптера
ls out/qwen3-8b-rulaw-lora

# A/B
cat out/qwen3-8b-rulaw-lora/ab/ab_report.md
python -c "import json;d=json.load(open('out/qwen3-8b-rulaw-lora/ab/ab_metrics.json'));print(d['comparison'])"
```

Проверить на HF (через API без токена):

```bash
curl -s https://huggingface.co/api/models/lawful-good-project/Qwen3-8B-RuLaw-predict | head -c 400
```

Ожидается JSON с `"id"` и списком файлов; `safetensors` в файлах — модель
загружена.

---

## 9. Что агент обязан сообщить в итоге

Отчёт должен содержать:

1. версию образа (digest из лога сборки или `docker images --digests`);
2. число обучающих примеров и эпох;
3. метрики A: F1, precision, recall, accuracy;
4. метрики B: те же;
5. `f1_delta`, `p_value`, доверительный интервал;
6. решение по таблице шага 5;
7. ссылки на артефакты: HF-репозиторий модели, пути к `ab_report.md`;
8. что не проверено (например, если публикация пропущена из-за отсутствия токена).

---

## 10. Запреты

- Не менять датасеты на HF (`norm-change-ru-full`, `norm-change-ru-holdout`).
- Не коммитить токены, чекпоинты и датасеты в GitHub.
- Не публиковать модель при неуспешном A/B как «улучшенную».
- Не удалять `out/` до публикации отчёта.
- Не использовать другие датасеты и модели без явного указания.

---

## 11. Диагностика

| Симптом | Причина | Действие |
|---|---|---|
| `CUDA not available` | нет GPU или не установлен NVIDIA Container Toolkit | `--gpus all`, проверить `nvidia-smi` |
| `CUDA out of memory` | мало VRAM | `--per-device-batch 1 --grad-accum 16 --max-length 1024 --lora-r 8` |
| `bitsandbytes` ошибка | несовместимая версия CUDA | образ содержит torch 2.4.1+cu121; не менять образ |
| `401` при публикации | нет или неверный `HF_TOKEN` | передать `-e HF_TOKEN`, права записи в репозиторий |
| датасет не загружается | нет сети или HF недоступен | повторить, проверить `curl https://huggingface.co` |
| A/B `parse_rate < 0.9` | модель не держит формат JSON | увеличить `--max-samples`, проверить промпт (файл `src/prompts.py`) |
| `f1_delta` около 0 | мало данных или шагов | `--max-samples 120000 --epochs 2` |

---

## 12. Чек-лист завершения

- [ ] `help` показывает все команды
- [ ] `smoke` завершился с кодом 0
- [ ] адаптер сохранён
- [ ] `ab_report.md` создан, числа приведены в отчёте
- [ ] решение по A/B принято по таблице, а не «на глаз»
- [ ] при успехе — публикация выполнена и проверена через API
- [ ] отчёт содержит метрики и что не проверено
