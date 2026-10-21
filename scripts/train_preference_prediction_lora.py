"""Train the purchase-preference adapter with 4-bit QLoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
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
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.preference_prediction import (  # noqa: E402
    PreferenceDatasetError,
    SYSTEM_PROMPT,
    model_input,
    read_jsonl,
    select_precision_flags,
)

MODEL_DIR = ROOT / "models" / "qwen3-vl-2b-hf"
OUTPUT_DIR = ROOT / "models" / "adapters" / "preference_prediction"
MAX_LENGTH = 512
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_training_records(path: Path, *, allow_synthetic: bool) -> list[dict]:
    records = read_jsonl(path)
    if not records:
        raise PreferenceDatasetError(f"No training records found in {path}")
    for record in records:
        record_id = record.get("id", "<unknown>")
        if record.get("task") != "preference_prediction":
            raise PreferenceDatasetError(f"Unexpected task in record {record_id}")
        if record.get("training_allowed") is not True:
            raise PreferenceDatasetError(f"Record {record_id} is not training-eligible")
        if record.get("source_type") == "synthetic" and not allow_synthetic:
            raise PreferenceDatasetError(
                "Synthetic records are present. Review them and pass "
                "--allow-synthetic explicitly to train."
            )
        if record.get("source_type") not in {"synthetic", "recorded_interactions"}:
            raise PreferenceDatasetError(f"Record {record_id} has an unknown source_type")
        score = record.get("preference_score")
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 1
        ):
            raise PreferenceDatasetError(f"Record {record_id} has an invalid preference_score")
        if not isinstance(record.get("interaction_history"), list) or not record[
            "interaction_history"
        ]:
            raise PreferenceDatasetError(f"Record {record_id} has no interaction history")
        if not isinstance(record.get("candidate_product"), dict):
            raise PreferenceDatasetError(f"Record {record_id} has no candidate product")
    return records


def token_ids(value) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def build_example(tokenizer, record: dict) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": model_input(record)},
    ]
    prompt_ids = token_ids(
        tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
    )
    target = json.dumps({"score": round(float(record["preference_score"]), 4)})
    full_ids = token_ids(
        tokenizer.apply_chat_template(
            messages + [{"role": "assistant", "content": target}],
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = token_ids(tokenizer(target, add_special_tokens=False))
        full_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
    if len(full_ids) > MAX_LENGTH:
        raise PreferenceDatasetError(
            f"Record {record.get('id')} exceeds the {MAX_LENGTH}-token input limit"
        )
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    if len(labels) != len(full_ids) or all(label == -100 for label in labels):
        raise PreferenceDatasetError(f"Record {record.get('id')} has no target tokens")
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must have a pad token")
    padding = MAX_LENGTH - len(full_ids)
    return {
        "input_ids": full_ids + [pad_id] * padding,
        "labels": labels + [-100] * padding,
        "attention_mask": [1] * len(full_ids) + [0] * padding,
    }


def collate(batch: list[dict]) -> dict:
    return {
        "input_ids": torch.tensor([item["input_ids"] for item in batch], dtype=torch.long),
        "labels": torch.tensor([item["labels"] for item in batch], dtype=torch.long),
        "attention_mask": torch.tensor(
            [item["attention_mask"] for item in batch], dtype=torch.long
        ),
    }


def select_compute_dtype(torch_module) -> tuple[object, bool, bool]:
    """Select BF16 where supported, otherwise FP16 for GPUs such as the T4."""
    use_bf16, use_fp16 = select_precision_flags(
        torch_module.cuda.is_bf16_supported()
    )
    return (
        torch_module.bfloat16 if use_bf16 else torch_module.float16,
        use_bf16,
        use_fp16,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/preference_prediction/train.jsonl")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Explicitly permit labelled synthetic training records",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        parser.error("--model-revision must be a 40-character commit SHA")
    if args.epochs <= 0 or args.lora_r < 1 or args.save_steps < 1:
        parser.error("--epochs, --lora-r, and --save-steps must be positive")

    model_dir = Path(args.model_dir).resolve()
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Local base checkpoint not found: {model_dir}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing adapter output: {output_dir}"
        )
    records = validate_training_records(data_path, allow_synthetic=args.allow_synthetic)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start 4-bit QLoRA training")
    compute_dtype, use_bf16, use_fp16 = select_compute_dtype(torch)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_list([build_example(tokenizer, row) for row in records])
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir),
        quantization_config=quantization,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    adapter = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=list(TARGET_MODULES),
            task_type="CAUSAL_LM",
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "task": "preference_prediction",
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "base_model_dir": str(model_dir),
        "base_model_revision_recorded_only": args.model_revision,
        "training_data": str(data_path),
        "training_data_sha256": sha256_file(data_path),
        "training_records": len(records),
        "source_types": sorted({row["source_type"] for row in records}),
        "synthetic_records": sum(row["source_type"] == "synthetic" for row in records),
        "label_contract": "0.0 to 1.0 preference score",
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "target_modules": list(TARGET_MODULES),
        "epochs": args.epochs,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
        optim="adamw_torch",
        dataloader_num_workers=0,
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(
        model=adapter,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate,
    )
    result = trainer.train()
    adapter.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    manifest.update(
        {
            "global_step": result.global_step,
            "training_loss": result.training_loss,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Preference adapter saved to {output_dir}")


if __name__ == "__main__":
    main()
