# ru-law-finetune
# GNU General Public License v3.0

IMAGE ?= ghcr.io/lawful-good-project/ru-law-finetune:latest
LOCAL ?= ru-law-finetune:local
OUT ?= $(CURDIR)/out
MODELS ?= $(CURDIR)/models
DOCKER_ARGS = --gpus all -v $(OUT):/out -v $(MODELS):/models

.PHONY: help build push smoke train eval abtest merge shell clean

help:
	@echo "make build   — собрать образ локально"
	@echo "make push    — собрать и запушить в GHCR (нужен docker login)"
	@echo "make smoke   — быстрый прогон на Qwen3-0.6B"
	@echo "make train   — полное дообучение (параметры по умолчанию)"
	@echo "make eval    — оценка готового адаптера"
	@echo "make abtest  — A/B: базовая модель против дообученной"
	@echo "make merge   — слияние адаптера с базой"
	@echo "make shell   — оболочка в контейнере"

build:
	docker build -t $(LOCAL) .

push: build
	docker tag $(LOCAL) $(IMAGE)
	docker push $(IMAGE)

smoke:
	docker run --rm $(DOCKER_ARGS) $(IMAGE) smoke

train:
	docker run --rm $(DOCKER_ARGS) $(IMAGE) train $(TRAIN_ARGS)

eval:
	docker run --rm $(DOCKER_ARGS) $(IMAGE) eval --adapter-dir /out/qwen3-8b-rulaw-lora $(EVAL_ARGS)

abtest:
	docker run --rm $(DOCKER_ARGS) $(IMAGE) abtest \
		--adapter-dir /out/qwen3-8b-rulaw-lora --out-dir /out/ab $(AB_ARGS)

merge:
	docker run --rm -v $(OUT):/out -v $(MODELS):/models $(IMAGE) merge \
		--adapter-dir /out/qwen3-8b-rulaw-lora $(MERGE_ARGS)

shell:
	docker run --rm -it $(DOCKER_ARGS) $(IMAGE) shell

clean:
	rm -rf $(OUT) $(MODELS)
