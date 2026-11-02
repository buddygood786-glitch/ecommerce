"""Train the product_copywriting LoRA adapter on the frozen, 4-bit-quantized
Qwen3-VL-2B-Instruct base model.

Usage:
    python scripts/train_product_copywriting_lora.py --pilot
    python scripts/train_product_copywriting_lora.py --epochs 3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

MODEL_DIR = "models/qwen3-vl-2b-hf"
FIXED_LEN = 200  # measured max example length was 184 tokens; rounded up with margin
SYSTEM_PROMPT = (
    'You generate grounded ecommerce product copy. Use only facts present in the '
    "supplied JSON. Do not invent materials, comfort, durability, waterproofing, "
    "certifications, brands, prices, warranty, or availability. Omit null and "
    "missing attributes. Write one concise factual description sentence. Return "
    'raw JSON only using exactly this schema: {"title":"...","description":"..."}'
)


def load_records(path: str, limit: int | None) -> list[dict]:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return records[:limit] if limit else records


def to_ids(value) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def build_example(tokenizer, record: dict) -> dict:
    user_content = json.dumps(
        {
            "category": record["category"],
            "subcategory": record["subcategory"],
            "audience": record["audience"],
            "attributes": record["attributes"],
        }
    )
    target = json.dumps(record["output"])

    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    prompt_ids = to_ids(tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True
    ))
    full_messages = prompt_messages + [{"role": "assistant", "content": target}]
    full_ids = to_ids(tokenizer.apply_chat_template(
        full_messages, tokenize=True, add_generation_prompt=False
    ))
    if full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = to_ids(tokenizer(target, add_special_tokens=False))
        full_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]

    # Fixed-length padding: every step allocates an identically-shaped tensor,
    # which the CUDA allocator can reuse cleanly instead of fragmenting under
    # tight VRAM as sequence lengths vary example to example.
    pad_id = tokenizer.pad_token_id
    pad_len = FIXED_LEN - len(full_ids)
    if pad_len < 0:
        full_ids, labels = full_ids[:FIXED_LEN], labels[:FIXED_LEN]
        pad_len = 0
    input_ids = full_ids + [pad_id] * pad_len
    labels = labels + [-100] * pad_len
    attention_mask = [1] * len(full_ids) + [0] * pad_len
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def collate(batch, pad_id):
    return {
        "input_ids": torch.tensor([item["input_ids"] for item in batch]),
        "labels": torch.tensor([item["labels"] for item in batch]),
        "attention_mask": torch.tensor([item["attention_mask"] for item in batch]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/product_copywriting/train.jsonl")
    parser.add_argument("--output-dir", default="models/adapters/product_copywriting")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="Small run: timing only, nothing saved")
    parser.add_argument("--pilot-samples", type=int, default=20)
    parser.add_argument("--pilot-steps", type=int, default=10)
    args = parser.parse_args()

    max_samples = args.pilot_samples if args.pilot else None
    max_steps = args.pilot_steps if args.pilot else -1

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model in 4-bit (this can take a minute)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map={"": 0},
    )
    print(f"Model loaded in {time.time() - t0:.1f}s")

    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading up to {max_samples or 'all'} training records from {args.data}...")
    records = load_records(args.data, max_samples)
    examples = [build_example(tokenizer, r) for r in records]
    dataset = Dataset.from_list(examples)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no" if args.pilot else "epoch",
        bf16=True,
        optim="adamw_torch",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    print("Starting training...")
    t0 = time.time()
    result = trainer.train()
    elapsed = time.time() - t0
    steps = result.global_step
    print(f"Training finished: {steps} steps in {elapsed:.1f}s ({elapsed / max(steps, 1):.2f}s/step)")

    if not args.pilot:
        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"Adapter saved to {args.output_dir}")
    else:
        full_steps_needed = (len(load_records(args.data, None)) * args.epochs) / (1 * 4)
        print(f"Pilot only — nothing saved. Estimated full run ({args.epochs} epochs, 900 records): "
              f"~{full_steps_needed * (elapsed / max(steps, 1)) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
