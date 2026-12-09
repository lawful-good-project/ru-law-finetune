# SPDX-License-Identifier: GPL-3.0-or-later
"""Слияние LoRA-адаптера с базовой моделью и публикация полных весов.

GNU General Public License v3.0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("merge")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--adapter-dir", required=True)
    p.add_argument("--out", default="/out/merged")
    p.add_argument("--push-to-repo", default=os.environ.get("PUSH_TO_REPO", ""))
    p.add_argument("--hf-token-env", default="HF_TOKEN")
    a = p.parse_args()

    log.info("загружаю базовую модель %s (bf16, CPU)", a.model)
    base = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="cpu",
        trust_remote_code=True)
    log.info("накладываю адаптер %s", a.adapter_dir)
    model = PeftModel.from_pretrained(base, a.adapter_dir)
    model = model.merge_and_unload()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(a.adapter_dir or a.model,
                                  trust_remote_code=True).save_pretrained(str(out))

    card = Path("/workspace/model_card.md")
    if card.exists():
        (out / "README.md").write_text(card.read_text(encoding="utf-8"),
                                       encoding="utf-8")
    log.info("объединённая модель: %s", out)

    token = os.environ.get(a.hf_token_env, "")
    if a.push_to_repo and token:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(a.push_to_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=a.push_to_repo,
                          repo_type="model",
                          commit_message="Add merged model (GNU GPL v3)")
        log.info("модель опубликована: https://huggingface.co/%s", a.push_to_repo)
    elif a.push_to_repo:
        log.warning("PUSH_TO_REPO задан, но токен пуст — публикация пропущена")

    print("RESULT " + json.dumps({"merged": str(out),
                                  "pushed": bool(a.push_to_repo and token)}))


if __name__ == "__main__":
    main()
