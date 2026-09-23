"""Merge the trained product_copywriting LoRA adapter into the base model's
weights, producing one standalone Hugging Face-format model. This merged,
pre-GGUF copy is kept (not just the final GGUF) so future training can
continue from it later.

Usage:
    python scripts/merge_product_copywriting_lora.py
"""

from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

BASE_DIR = "models/qwen3-vl-2b-hf"
ADAPTER_DIR = "models/adapters/product_copywriting/checkpoint-450"
OUTPUT_DIR = "models/qwen3-vl-2b-product-copywriting-merged"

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
print("Done.")
