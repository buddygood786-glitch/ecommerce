"""Train Adapter 4 as a text-only 4-bit QLoRA adapter over Qwen3-VL-2B-Instruct."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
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
MODEL_DIR = ROOT / "models" / "qwen3-vl-2b-hf"
OUTPUT_DIR = ROOT / "models" / "adapters" / "recommendation_explanation"
MAX_LENGTH = 448
LEARNING_RATE = 2e-4
TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 4
OPTIMIZER = "adamw_torch"
GRADIENT_CHECKPOINTING = True
LORA_DROPOUT = 0.05
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
BF16 = True
SAVE_STRATEGY = "steps"
DEFAULT_SAVE_STEPS = 200
LOGGING_STEPS = 1
DATALOADER_NUM_WORKERS = 0
RESUME_CONFIGURATION_KEYS = (
    "base_model_dir",
    "base_model_revision",
    "training_data",
    "training_data_sha256",
    "epochs",
    "lora_r",
    "lora_alpha",
    "max_length",
    "learning_rate",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "optimizer",
    "gradient_checkpointing",
    "lora_dropout",
    "target_modules",
    "bf16",
    "save_strategy",
    "save_steps",
    "logging_steps",
    "dataloader_num_workers",
    "seed",
    "allow_synthetic",
    "quantization",
)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def resolve_output_dir(
    path: str | Path,
    *,
    protected_output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    output_dir = Path(path).resolve()
    protected_path = Path(protected_output_dir).resolve()
    if _is_within(output_dir, protected_path):
        raise ValueError(
            f"Refusing to use the protected trial adapter directory or its contents: "
            f"{output_dir}"
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite Adapter 4 output: {output_dir}. "
            "Choose a new --output-dir."
        )
    return output_dir


def find_latest_valid_checkpoint(
    output_dir: str | Path,
    expected_configuration: dict | None = None,
) -> Path | None:
    output_path = Path(output_dir).resolve()
    checkpoints = []
    for candidate in output_path.glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", candidate.name)
        if candidate.is_dir() and match:
            checkpoints.append((int(match.group(1)), candidate))

    for step, checkpoint in sorted(checkpoints, reverse=True):
        required_files = (
            "optimizer.pt",
            "scheduler.pt",
            "trainer_state.json",
            "training_args.bin",
            "adapter_config.json",
        )
        if any(
            not (checkpoint / filename).is_file()
            or (checkpoint / filename).stat().st_size == 0
            for filename in required_files
        ):
            continue
        try:
            adapter_configuration = json.loads(
                (checkpoint / "adapter_config.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            continue
        if expected_configuration is not None and (
            adapter_configuration.get("r") != expected_configuration.get("lora_r")
            or adapter_configuration.get("lora_alpha")
            != expected_configuration.get("lora_alpha")
        ):
            continue
        adapter_weights = (
            checkpoint / "adapter_model.safetensors",
            checkpoint / "adapter_model.bin",
        )
        if not any(path.is_file() and path.stat().st_size > 0 for path in adapter_weights):
            continue
        rng_files = tuple(checkpoint.glob("rng_state*.pth"))
        if not any(path.is_file() and path.stat().st_size > 0 for path in rng_files):
            continue
        try:
            state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if state.get("global_step") != step:
            continue
        if not isinstance(state.get("max_steps"), int) or state["max_steps"] < 1:
            continue
        return checkpoint
    return None


def resolve_resume_checkpoint(
    output_dir: str | Path,
    expected_configuration: dict,
    *,
    protected_output_dir: str | Path = OUTPUT_DIR,
) -> Path:
    output_path = Path(output_dir).resolve()
    if _is_within(output_path, Path(protected_output_dir).resolve()):
        raise ValueError(
            f"Refusing to resume into the protected trial adapter directory or its "
            f"contents: {output_path}"
        )
    if not output_path.is_dir():
        raise FileNotFoundError(
            f"Cannot resume: output directory does not exist: {output_path}"
        )

    manifest_path = output_path / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"Cannot resume: run manifest is missing from {output_path}"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Cannot resume: run manifest is unreadable in {output_path}"
        ) from exc

    mismatched = [
        key
        for key in RESUME_CONFIGURATION_KEYS
        if manifest.get(key) != expected_configuration.get(key)
    ]
    if mismatched:
        raise ValueError(
            "Cannot resume because the saved run configuration does not match "
            f"this command: {', '.join(mismatched)}"
        )
    if manifest.get("completed_at"):
        raise ValueError(
            f"Cannot resume: this training run is already marked complete in {output_path}"
        )

    checkpoint = find_latest_valid_checkpoint(output_path, expected_configuration)
    if checkpoint is None:
        raise ValueError(
            f"Cannot resume: no valid Trainer checkpoint found in {output_path}. "
            "The directory was left unchanged."
        )
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if state["global_step"] >= state["max_steps"]:
        raise ValueError(
            f"Cannot resume: latest valid checkpoint {checkpoint} already completed "
            "the configured training steps."
        )
    return checkpoint


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_ids(value) -> list[int]:
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def build_example(tokenizer, record: dict) -> dict:
    from promoterx.recommendation_explanation import SYSTEM_PROMPT, model_input

    prompt_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": model_input(record)},
    ]
    target = record["reference"]
    prompt_ids = to_ids(
        tokenizer.apply_chat_template(
            prompt_messages, tokenize=True, add_generation_prompt=True
        )
    )
    full_messages = prompt_messages + [{"role": "assistant", "content": target}]
    full_ids = to_ids(
        tokenizer.apply_chat_template(
            full_messages, tokenize=True, add_generation_prompt=False
        )
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        target_ids = to_ids(tokenizer(target, add_special_tokens=False))
        full_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]

    if len(full_ids) > MAX_LENGTH:
        full_ids = full_ids[:MAX_LENGTH]
    labels = [-100] * min(len(prompt_ids), len(full_ids))
    labels.extend(full_ids[len(labels) :])
    if not any(label != -100 for label in labels):
        raise ValueError(f"Example {record.get('id', '<unknown>')} has no target tokens")

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("Tokenizer must have a pad token (or an EOS token to use as padding)")
    pad_length = MAX_LENGTH - len(full_ids)
    return {
        "input_ids": full_ids + [pad_id] * pad_length,
        "labels": labels + [-100] * pad_length,
        "attention_mask": [1] * len(full_ids) + [0] * pad_length,
    }


def load_training_records(path: Path, *, allow_synthetic: bool) -> list[dict]:
    from promoterx.recommendation_explanation import read_jsonl

    records = read_jsonl(path)
    if not records:
        raise ValueError(f"No training records found in {path}")
    for record in records:
        if record.get("task") != "recommendation_explanation":
            raise ValueError(f"Unexpected task in record {record.get('id', '<unknown>')}")
        if record.get("training_allowed") is not True:
            raise ValueError(f"Record {record.get('id', '<unknown>')} is not training-eligible")
        if record.get("source_type") == "synthetic" and not allow_synthetic:
            raise ValueError(
                "Synthetic records are present. Pass --allow-synthetic only after "
                "reviewing the labelled synthetic dataset."
            )
        if record.get("source_type") not in {"recorded_interactions", "synthetic"}:
            raise ValueError(f"Record {record.get('id', '<unknown>')} has an unknown source_type")
    return records


def collate(batch: list[dict]) -> dict:
    return {
        "input_ids": torch.tensor([item["input_ids"] for item in batch], dtype=torch.long),
        "labels": torch.tensor([item["labels"] for item in batch], dtype=torch.long),
        "attention_mask": torch.tensor(
            [item["attention_mask"] for item in batch], dtype=torch.long
        ),
    }


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/recommendation_explanation/train.jsonl")
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument(
        "--model-revision",
        required=True,
        help=(
            "Hugging Face commit SHA to record for the local model directory; "
            "local checkpoint provenance is not verified"
        ),
    )
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Adapter run directory; existing paths require --resume and a valid checkpoint",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest valid Trainer checkpoint in --output-dir",
    )
    parser.add_argument(
        "--save-steps",
        type=positive_int,
        default=DEFAULT_SAVE_STEPS,
        help="Save a resumable Trainer checkpoint every N optimizer steps (default: 200)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow records explicitly marked source_type=synthetic",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    model_dir = Path(args.model_dir).resolve()
    data_path = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"Local base checkpoint not found: {model_dir}. Download it separately; "
            "training never downloads model files automatically."
        )
    if not data_path.is_file():
        raise FileNotFoundError(f"Training data not found: {data_path}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        raise ValueError("--model-revision must be a 40-character commit SHA")

    training_data_hash = sha256_file(data_path)
    run_configuration = {
        "base_model_dir": str(model_dir),
        "base_model_revision": args.model_revision,
        "training_data": str(data_path),
        "training_data_sha256": training_data_hash,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_r * 2,
        "max_length": MAX_LENGTH,
        "learning_rate": LEARNING_RATE,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "optimizer": OPTIMIZER,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "lora_dropout": LORA_DROPOUT,
        "target_modules": list(TARGET_MODULES),
        "bf16": BF16,
        "save_strategy": SAVE_STRATEGY,
        "save_steps": args.save_steps,
        "logging_steps": LOGGING_STEPS,
        "dataloader_num_workers": DATALOADER_NUM_WORKERS,
        "seed": args.seed,
        "allow_synthetic": args.allow_synthetic,
        "quantization": "NF4 4-bit, double quantization, BF16 compute",
    }
    resume_checkpoint = None
    if args.resume:
        resume_checkpoint = resolve_resume_checkpoint(
            output_dir,
            run_configuration,
        )
    else:
        output_dir = resolve_output_dir(output_dir)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start 4-bit QLoRA training.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU/PyTorch build does not support the required BF16 compute.")

    records = load_training_records(data_path, allow_synthetic=args.allow_synthetic)
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    examples = [build_example(tokenizer, record) for record in records]
    dataset = Dataset.from_list(examples)

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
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
            lora_dropout=LORA_DROPOUT,
            bias="none",
            target_modules=list(TARGET_MODULES),
            task_type="CAUSAL_LM",
        ),
    )
    adapter.print_trainable_parameters()

    if not args.resume:
        output_dir.mkdir(parents=True, exist_ok=False)
    free_vram, total_vram = torch.cuda.mem_get_info()
    run_manifest = {
        "task": "recommendation_explanation",
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        **run_configuration,
        "base_model_revision_verification": (
            "requested_revision_recorded_only; local checkpoint provenance is not verified"
        ),
        "training_records": len(records),
        "synthetic_records": sum(
            record["source_type"] == "synthetic" for record in records
        ),
        "lora_dropout": LORA_DROPOUT,
        "target_modules": list(TARGET_MODULES),
        "learning_rate": LEARNING_RATE,
        "per_device_train_batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "optimizer": OPTIMIZER,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "vram_total_mib": round(total_vram / 1024**2),
        "vram_free_at_start_mib": round(free_vram / 1024**2),
        "versions": {
            package: package_version(package)
            for package in (
                "torch",
                "transformers",
                "datasets",
                "peft",
                "accelerate",
                "bitsandbytes",
                "safetensors",
            )
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output_dir / "run_manifest.json"
    if not args.resume:
        manifest_path.write_text(
            json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
        )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        logging_steps=LOGGING_STEPS,
        save_strategy=SAVE_STRATEGY,
        save_steps=args.save_steps,
        bf16=BF16,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        optim=OPTIMIZER,
        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        report_to=[],
        seed=args.seed,
    )
    trainer = Trainer(
        model=adapter,
        args=training_args,
        train_dataset=dataset,
        data_collator=collate,
    )
    started = time.monotonic()
    resumed_at = datetime.now(timezone.utc).isoformat() if args.resume else None
    result = trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None
    )
    adapter.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    elapsed_seconds = round(time.monotonic() - started, 2)
    if args.resume:
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        resume_history = run_manifest.get("resume_history", [])
        resume_history.append(
            {
                "checkpoint": str(resume_checkpoint),
                "resumed_at": resumed_at,
                "elapsed_seconds": elapsed_seconds,
            }
        )
        run_manifest["resume_history"] = resume_history
        run_manifest["last_segment_elapsed_seconds"] = elapsed_seconds
    else:
        run_manifest["elapsed_seconds"] = elapsed_seconds
    run_manifest.update(
        {
            "global_step": result.global_step,
            "training_loss": result.training_loss,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Adapter 4 saved to {output_dir}")


if __name__ == "__main__":
    main()
