#!/usr/bin/env bash
# Точка входа контейнера ru-law-finetune.
# GNU General Public License v3.0
set -euo pipefail

export PYTHONPATH=/workspace/src
mkdir -p /out /models
export HF_HOME="${HF_HOME:-/models}"

usage() {
  cat <<'EOF'
ru-law-finetune — дообучение Qwen3-8B на датасете Norm Change RU

  train   [аргументы train.py]    QLoRA-дообучение и оценка на holdout
  eval    [аргументы eval]        оценка адаптера на проверочном наборе
  abtest  [аргументы abtest]      A/B: базовая модель против дообученной
  merge   [аргументы merge.py]    слияние адаптера с базовой моделью
  smoke   быстрый прогон на Qwen3-0.6B (проверка конвейера)
  shell   интерактивная оболочка

Переменные окружения:
  HF_TOKEN        токен Hugging Face (нужен только для публикации)
  BASE_MODEL      базовая модель (по умолчанию Qwen/Qwen3-8B)
  PUSH_TO_REPO    репозиторий для публикации, например
                  lawful-good-project/Qwen3-8B-RuLaw-predict
  OUTPUT_DIR      каталог результатов (по умолчанию /out/qwen3-8b-rulaw-lora)
EOF
}

case "${1:-train}" in
  train)   shift || true; exec python /workspace/src/train.py "$@" ;;
  eval)    shift || true; exec python /workspace/src/evaluate_model.py "$@" ;;
  merge)   shift || true; exec python /workspace/src/merge.py "$@" ;;
  abtest)  shift || true; exec python /workspace/src/abtest.py "$@" ;;
  smoke)   shift || true
           exec python /workspace/src/train.py --smoke \
                --model "${SMOKE_MODEL:-Qwen/Qwen3-0.6B}" \
                --output-dir "${OUTPUT_DIR:-/out/smoke}" "$@" ;;
  shell)   shift || true; exec bash "$@" ;;
  help|-h|--help) usage ;;
  *)       exec python "$@" ;;
esac
