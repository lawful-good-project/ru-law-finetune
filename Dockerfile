# syntax=docker/dockerfile:1.7
#
# ru-law-finetune — окружение для дообучения Qwen3-8B на датасете Norm Change RU
# и оценки на проверочном наборе.
#
# GNU General Public License v3.0 (см. LICENSE)
#
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

LABEL org.opencontainers.image.title="ru-law-finetune" \
      org.opencontainers.image.description="QLoRA fine-tuning of Qwen3-8B on Russian legal amendment data and evaluation on a temporal holdout" \
      org.opencontainers.image.licenses="GPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/lawful-good-project/ru-law-finetune"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    TOKENIZERS_PARALLELISM=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git bash jq tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /workspace/requirements.txt

COPY src /workspace/src
COPY docker/entrypoint.sh /workspace/entrypoint.sh
COPY Makefile /workspace/Makefile
COPY LICENSE /workspace/LICENSE
COPY README.md /workspace/README.md
COPY model_card.md /workspace/model_card.md
RUN chmod +x /workspace/entrypoint.sh

ENV PYTHONPATH=/workspace/src
WORKDIR /workspace/src

# Каталоги монтируются снаружи: результаты, кэш моделей, токен HF
VOLUME ["/out", "/models"]
EXPOSE 7860

ENTRYPOINT ["/usr/bin/tini", "--", "/workspace/entrypoint.sh"]
CMD ["train"]
