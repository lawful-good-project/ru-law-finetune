# SPDX-License-Identifier: GPL-3.0-or-later
"""QLoRA-дообучение Qwen3-8B на датасете Norm Change RU.

Схема: 4-битная квантизация NF4 + LoRA по всем линейным слоям, обучение на
chat-формате с ответом в виде JSON, затем автоматическая оценка на проверочном
наборе после даты отсечки.

GNU General Public License v3.0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, TrainingArguments)

import data
from abtest import run_ab_test
from prompts import build_messages

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("train")

DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_OUTPUT = "/out/qwen3-8b-rulaw-lora"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="QLoRA fine-tuning for Norm Change RU")
    p.add_argument("--model", default=os.environ.get("BASE_MODEL", DEFAULT_MODEL))
    p.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", DEFAULT_OUTPUT))
    p.add_argument("--max-samples", type=int, default=60_000,
                   help="сколько обучающих строк взять (0 — все)")
    p.add_argument("--eval-samples", type=int, default=3_000)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--per-device-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-4bit", action="store_true", help="обучать в bf16 без квантизации")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="быстрый прогон: 200 примеров, 20 шагов")
    p.add_argument("--skip-eval", action="store_true",
                   help="не запускать A/B-тест после обучения")
    p.add_argument("--dry-run", action="store_true",
                   help="собрать данные, модель и тренер, но не обучать")
    p.add_argument("--push-to-repo", default=os.environ.get("PUSH_TO_REPO", ""))
    p.add_argument("--hf-token-env", default="HF_TOKEN")
    p.add_argument("--train-file", default=None, help="локальный parquet вместо HF")
    p.add_argument("--holdout-file", default=None)
    return p.parse_args(argv)


def pick_kwargs(cls, kwargs: dict) -> dict:
    """Оставляет только те аргументы, которые поддерживает текущая версия."""
    from dataclasses import fields as dc_fields
    try:
        valid = {f.name for f in dc_fields(cls)}
    except TypeError:
        import inspect
        valid = set(inspect.signature(cls.__init__).parameters)
    unknown = {k: v for k, v in kwargs.items() if k not in valid}
    if unknown:
        log.warning("игнорирую неподдерживаемые аргументы %s: %s", cls.__name__,
                    list(unknown))
    return {k: v for k, v in kwargs.items() if k in valid}


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True,
                                       use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_model(name: str, use_4bit: bool, allow_cpu: bool):
    has_cuda = torch.cuda.is_available()
    if not has_cuda and not allow_cpu:
        log.error("CUDA не найдена. Для 8B нужен GPU (≥16 ГБ VRAM). "
                  "Для проверки конвейера на CPU используйте --allow-cpu "
                  "и модель поменьше, например Qwen/Qwen3-0.6B.")
        sys.exit(2)
    if has_cuda:
        log.info("GPU: %s, %.1f ГБ", torch.cuda.get_device_name(0),
                 torch.cuda.get_device_properties(0).total_memory / 2**30)
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if use_4bit and has_cuda:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if has_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.config.use_cache = False
    return model, (use_4bit and has_cuda)


def main(argv=None):
    args = parse_args(argv)
    if args.smoke:
        args.max_samples = 200
        args.eval_samples = 100
        args.epochs = 1.0
        args.grad_accum = 1
        log.info("режим smoke: 200 примеров, короткий прогон")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    tokenizer = load_tokenizer(args.model)
    train_df = data.load_train(args.max_samples, args.seed, args.train_file)
    log.info("состав train: %s", data.describe(train_df))

    ds = data.to_chat_dataset(train_df, tokenizer, args.max_length)
    log.info("примеров для обучения: %d", len(ds))
    log.info("пример промпта:\n%s", ds[0]["text"][:1200])

    model, quantized = load_model(args.model, not args.no_4bit, args.allow_cpu)
    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    from trl import SFTConfig, SFTTrainer

    sft_kwargs = dict(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        logging_steps=10,
        save_strategy="no",
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        optim="paged_adamw_8bit" if quantized else "adamw_torch",
        report_to="none",
        seed=args.seed,
        max_length=args.max_length,          # trl >= 0.17
        max_seq_length=args.max_length,      # trl 0.16
        dataset_text_field="text",
        packing=False,
        completion_only_loss=False,
    )
    if args.smoke:
        sft_kwargs["max_steps"] = 20
    sft_config = SFTConfig(**pick_kwargs(SFTConfig, sft_kwargs))
    # TrainingArguments знает не всё, что нужно SFTConfig: переносим остатки
    for key, value in sft_kwargs.items():
        if not hasattr(sft_config, key):
            setattr(sft_config, key, value)

    trainer_cls = SFTTrainer
    try:
        trainer = trainer_cls(model=model, args=sft_config, train_dataset=ds,
                              processing_class=tokenizer)
    except TypeError:
        trainer = trainer_cls(model=model, args=sft_config, train_dataset=ds,
                              tokenizer=tokenizer)

    if args.dry_run:
        log.info("dry-run: данные, модель и тренер собраны успешно; обучение "
                 "не запускается")
        print("RESULT " + json.dumps({"dry_run": True,
                                      "train_examples": len(ds),
                                      "trainable_params": int(
                                          sum(p.numel() for p in
                                              model.parameters()
                                              if p.requires_grad))}))
        return 0

    trainer.train()
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    log.info("адаптер сохранён в %s", out)

    summary = {"model": args.model, "adapter": str(out),
               "train_examples": len(ds), "quantized": quantized,
               "train": data.describe(train_df)}

    if not args.skip_eval:
        # освобождаем память: A/B загружает модели заново
        del trainer, model
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        log.info("запускаю A/B-тест: базовая модель против дообученной")
        report = run_ab_test(
            base_model=args.model,
            adapter_dir=str(out),
            max_samples=args.eval_samples,
            max_length=args.max_length,
            holdout_file=args.holdout_file,
            seed=args.seed,
            batch_size=args.per_device_batch,
            out_dir=str(out / "ab"),
        )
        summary["ab"] = {"a": report["a"], "b": report["b"],
                         "comparison": report["comparison"]}
        (out / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        cmp_ = report["comparison"]
        log.info("A/B: F1 база %.4f → дообученная %.4f (%+.4f), p=%.3g, %s",
                 cmp_["f1_a"], cmp_["f1_b"], cmp_["f1_delta"],
                 cmp_["mcnemar"]["p_value"], cmp_["verdict"])
        if not cmp_["significant"] and cmp_["f1_delta"] <= 0:
            log.warning("A/B не показал улучшения: %s", cmp_["verdict"])

    token = os.environ.get(args.hf_token_env, "")
    if args.push_to_repo:
        if not token:
            log.warning("PUSH_TO_REPO задан, но токен %s пуст — пропускаю "
                        "публикацию", args.hf_token_env)
        else:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            api.create_repo(args.push_to_repo, repo_type="model", exist_ok=True)
            api.upload_folder(folder_path=str(out), repo_id=args.push_to_repo,
                              repo_type="model",
                              commit_message="Add QLoRA adapter (GNU GPL v3)")
            log.info("адаптер опубликован: https://huggingface.co/%s",
                     args.push_to_repo)

    print("RESULT " + json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
