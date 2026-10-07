"""Merge the trained product_copywriting LoRA adapter into the base model's
weights, producing one standalone Hugging Face-format model. This merged,
pre-GGUF copy is kept (not just the final GGUF) so future training can
continue from it later.

Usage:
    python scripts/merge_product_copywriting_lora.py
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE_DIR = "models/qwen3-vl-2b-hf"
ADAPTER_DIR = "models/adapters/product_copywriting/checkpoint-450"
OUTPUT_DIR = "models/qwen3-vl-2b-product-copywriting-merged"


def fix_tokenizer_config_for_gguf_conversion(output_dir: str) -> None:
    """processor.save_pretrained() under transformers 5.x rewrites
    additional_special_tokens into an extra_special_tokens field that older
    transformers (e.g. 4.57.6, which llama.cpp's convert_hf_to_gguf.py is
    pinned to) can't load, raising AttributeError on `.keys()`. The base
    model's own tokenizer never changes during LoRA training, so restore its
    original fields directly rather than carrying the broken ones forward.
    """
    base_config = json.loads((Path(BASE_DIR) / "tokenizer_config.json").read_text(encoding="utf-8"))
    config_path = Path(output_dir) / "tokenizer_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["additional_special_tokens"] = base_config["additional_special_tokens"]
    config["add_bos_token"] = base_config["add_bos_token"]
    for stale_key in ("extra_special_tokens", "is_local", "local_files_only"):
        config.pop(stale_key, None)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

print("Loading base model in bf16 (unquantized, for a clean merge)...")
base_model = Qwen3VLForConditionalGeneration.from_pretrained(BASE_DIR, torch_dtype=torch.bfloat16)
processor = AutoProcessor.from_pretrained(BASE_DIR)

print(f"Loading adapter from {ADAPTER_DIR} ...")
model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)

print("Merging adapter into base weights...")
merged = model.merge_and_unload()

print(f"Saving merged model to {OUTPUT_DIR} ...")
merged.save_pretrained(OUTPUT_DIR, safe_serialization=True)
processor.save_pretrained(OUTPUT_DIR)
fix_tokenizer_config_for_gguf_conversion(OUTPUT_DIR)
print("Done.")
