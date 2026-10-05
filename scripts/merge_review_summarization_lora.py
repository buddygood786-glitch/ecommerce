"""Merge the trained review_summarization LoRA adapter into the base model's
weights, producing one standalone Hugging Face-format model, same pattern as
merge_product_copywriting_lora.py.

Usage:
    python scripts/merge_review_summarization_lora.py --adapter models/adapters/review_summarization/checkpoint-90
"""

from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

BASE_DIR = "models/qwen3-vl-2b-hf"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to the chosen checkpoint dir, e.g. models/adapters/review_summarization/checkpoint-90")
    parser.add_argument("--output-dir", default="models/qwen3-vl-2b-review-summarization-merged")
    args = parser.parse_args()

    print("Loading base model in bf16 (unquantized, for a clean merge)...")
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(BASE_DIR, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR)

    print(f"Loading adapter from {args.adapter} ...")
    model = PeftModel.from_pretrained(base_model, args.adapter)

    print("Merging adapter into base weights...")
    merged = model.merge_and_unload()

    print(f"Saving merged model to {args.output_dir} ...")
    merged.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
