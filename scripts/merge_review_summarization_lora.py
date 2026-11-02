"""Merge the trained review_summarization LoRA adapter into the base model's
weights, producing one standalone Hugging Face-format model, same pattern as
merge_product_copywriting_lora.py.

Usage:
    python scripts/merge_review_summarization_lora.py --adapter models/adapters/review_summarization/checkpoint-90
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

BASE_DIR = "models/qwen3-vl-2b-hf"


def fix_tokenizer_config_for_gguf_conversion(output_dir: str) -> None:
    """tokenizer.save_pretrained() under transformers 5.x rewrites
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
    fix_tokenizer_config_for_gguf_conversion(args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
