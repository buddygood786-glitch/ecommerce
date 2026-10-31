"""DPO fine-tune on top of the already-SFT-trained review_summarization
adapter (checkpoint-135 of the v4-concise retrain by default), using the
chosen/rejected pairs from generate_review_summarization_dpo_data.py.

No separate reference model is loaded: DPOTrainer's documented behavior
for a PeftModel with no ref_model passed is to use the same underlying
weights with the adapter disabled as the frozen reference, which is the
standard low-memory approach for LoRA-based DPO and avoids holding two
full copies of the model on this hardware.

Learning rate deliberately stays far below the SFT run's (1e-6 default
vs. 2e-4) -- directly informed by this project's own history: a
repeat_penalty of 1.3 applied to this same small model broke it into
incoherent rambling (see docs/records -- modelClient.js's commit log).
That's a different mechanism (decoding-time, not training-time) but the
same lesson: this model is fragile to aggressive intervention, so DPO
starts conservative and should be re-evaluated before going stronger.

Usage:
    python scripts/train_review_summarization_dpo.py --pilot
    python scripts/train_review_summarization_dpo.py --epochs 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from trl import DPOConfig, DPOTrainer

MODEL_DIR = "models/qwen3-vl-2b-hf"
SYSTEM_PROMPT = (
    "Write one concise, grounded summary sentence covering the supplied "
    "product reviews. Use only what the reviews state. Do not invent "
    "causes, comfort, quality, or durability claims. Do not change which "
    "product part a claim refers to. Preserve sentiment and disagreements "
    "exactly. Do not change the product category. Return the summary "
    "sentence as plain text, nothing else."
)


def load_records(path: str, limit: int | None) -> list[dict]:
    records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return records[:limit] if limit else records


def build_dataset(tokenizer, records: list[dict]) -> Dataset:
    rows = []
    for r in records:
        user_content = json.dumps({"category": r["category"], "reviews": r["reviews"]})
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        rows.append({"prompt": prompt, "chosen": r["chosen"], "rejected": r["rejected"]})
    return Dataset.from_list(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/review_summarization_dpo/train.jsonl")
    parser.add_argument("--base-adapter", default="models/adapters/review_summarization_v4_concise/checkpoint-135",
                         help="The already-SFT-trained adapter DPO continues from")
    parser.add_argument("--output-dir", default="models/adapters/review_summarization_dpo")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--beta", type=float, default=0.1, help="DPO temperature -- higher = stronger preference signal")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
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

    print(f"Loading base model in 4-bit + adapter from {args.base_adapter} ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    t0 = time.time()
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, quantization_config=bnb_config, device_map={"": 0},
    )
    model = PeftModel.from_pretrained(base_model, args.base_adapter, is_trainable=True)
    print(f"Model loaded in {time.time() - t0:.1f}s")
    model.print_trainable_parameters()

    print(f"Loading up to {max_samples or 'all'} preference pairs from {args.data}...")
    records = load_records(args.data, max_samples)
    dataset = build_dataset(tokenizer, records)

    training_args = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=384,
        logging_steps=1,
        save_strategy="no" if args.pilot else "epoch",
        bf16=True,
        optim="adamw_torch",
        report_to=[],
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("Starting DPO training...")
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
        total_records = len(load_records(args.data, None))
        full_steps_needed = (total_records * args.epochs) / (1 * 4)
        print(f"Pilot only — nothing saved. Estimated full run ({args.epochs} epoch(s), {total_records} records): "
              f"~{full_steps_needed * (elapsed / max(steps, 1)) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
