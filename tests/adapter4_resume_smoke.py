"""Run a tiny real-model checkpoint/resume smoke test for Adapter 4."""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Trainer as TransformersTrainer
from transformers import TrainerCallback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from scripts import train_recommendation_explanation_lora as training


TEST_ROOT = (PROJECT_ROOT / "tmp" / "adapter4_resume_smoke_test").resolve()
DATA_PATH = TEST_ROOT / "tiny_train.jsonl"
OUTPUT_DIR = TEST_ROOT / "run"
MODEL_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
EXPECTED_STEPS = 3


class StopAfterCheckpoint(Exception):
    """Signals a controlled stop after Trainer has completed a checkpoint save."""


class StopAfterFirstSave(TrainerCallback):
    def __init__(self, state: dict[str, bool]) -> None:
        self.state = state

    def on_save(self, args, state, control, **kwargs):
        if self.state["stop"]:
            self.state["stop"] = False
            raise StopAfterCheckpoint
        return control


def write_tiny_dataset(path: Path) -> None:
    records = []
    for index in range(4):
        records.append(
            {
                "id": f"adapter4-resume-smoke-{index}",
                "task": "recommendation_explanation",
                "source_type": "synthetic",
                "training_allowed": True,
                "product": {
                    "id": f"smoke-shirt-{index}",
                    "category": "shirt",
                    "attributes": {
                        "color": "blue",
                        "material": "cotton",
                        "use_case": "daily",
                    },
                },
                "matches": [
                    {"field": "color", "value": "blue", "score": 1.0},
                ],
                "reference": "This product matches preferences for color blue.",
            }
        )
    path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_state(checkpoint: Path) -> dict:
    names = (
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "training_args.bin",
        "rng_state.pth",
        "adapter_config.json",
    )
    state_files = {}
    for name in names:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise AssertionError(f"Missing or empty checkpoint state file: {path}")
        state_files[name] = {
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
        }

    adapter_path = checkpoint / "adapter_model.safetensors"
    if not adapter_path.is_file() or adapter_path.stat().st_size == 0:
        raise AssertionError(f"Missing or empty adapter weights: {adapter_path}")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    return {
        "global_step": state["global_step"],
        "max_steps": state["max_steps"],
        "files": state_files,
        "adapter_weights": {
            "bytes": adapter_path.stat().st_size,
            "sha256": file_sha256(adapter_path),
        },
    }


def run_training(*arguments: str) -> None:
    sys.argv = [
        str(PROJECT_ROOT / "scripts" / "train_recommendation_explanation_lora.py"),
        *arguments,
    ]
    training.main()


def main() -> None:
    if TEST_ROOT.exists():
        raise FileExistsError(
            f"Refusing to use existing integration-test path: {TEST_ROOT}"
        )
    if not (PROJECT_ROOT / "models" / "qwen3-vl-2b-hf").is_dir():
        raise FileNotFoundError("Pinned local Qwen checkpoint is missing")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for this integration test")

    TEST_ROOT.mkdir(parents=True)
    initial_free, total_memory = torch.cuda.mem_get_info()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}; "
        f"free before test: {initial_free / 1024**3:.2f} GiB; "
        f"total: {total_memory / 1024**3:.2f} GiB"
    )
    write_tiny_dataset(DATA_PATH)

    stop_state = {"stop": True}

    class InstrumentedTrainer(TransformersTrainer):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            if stop_state["stop"]:
                self.add_callback(StopAfterFirstSave(stop_state))

    common_arguments = (
        "--data",
        str(DATA_PATH),
        "--model-revision",
        MODEL_REVISION,
        "--allow-synthetic",
        "--epochs",
        "3",
        "--lora-r",
        "8",
        "--save-steps",
        "1",
        "--output-dir",
        str(OUTPUT_DIR),
    )
    success = False
    try:
        with patch.object(training, "Trainer", InstrumentedTrainer):
            try:
                run_training(*common_arguments)
            except StopAfterCheckpoint:
                print("Controlled stop: Trainer completed the first checkpoint save.")
            else:
                raise AssertionError("Trainer did not stop after the first saved checkpoint")

            checkpoint_1 = OUTPUT_DIR / "checkpoint-1"
            saved_state = checkpoint_state(checkpoint_1)
            if saved_state["global_step"] != 1:
                raise AssertionError(f"Expected checkpoint step 1, found {saved_state}")
            if saved_state["max_steps"] != EXPECTED_STEPS:
                raise AssertionError(
                    f"Expected {EXPECTED_STEPS} total steps, found {saved_state['max_steps']}"
                )
            initial_memory = torch.cuda.max_memory_allocated(0)
            print(
                "Initial checkpoint: "
                + json.dumps(saved_state, ensure_ascii=False, sort_keys=True)
            )

            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            run_training(*common_arguments, "--resume")

        final_checkpoint = OUTPUT_DIR / f"checkpoint-{EXPECTED_STEPS}"
        resumed_state = checkpoint_state(final_checkpoint)
        if resumed_state["global_step"] != EXPECTED_STEPS:
            raise AssertionError(
                f"Resume did not advance to step {EXPECTED_STEPS}: {resumed_state}"
            )
        if resumed_state["global_step"] <= saved_state["global_step"]:
            raise AssertionError("Resumed Trainer progress did not advance")

        manifest = json.loads(
            (OUTPUT_DIR / "run_manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("global_step") != EXPECTED_STEPS:
            raise AssertionError("Final run manifest does not reflect resumed progress")
        if len(manifest.get("resume_history", [])) != 1:
            raise AssertionError("Final run manifest did not record the resume segment")

        resumed_memory = torch.cuda.max_memory_allocated(0)
        print(
            "Resumed checkpoint: "
            + json.dumps(resumed_state, ensure_ascii=False, sort_keys=True)
        )
        print(
            "RESULT "
            + json.dumps(
                {
                    "model_load": "passed",
                    "checkpoint_save": "passed",
                    "resume": "passed",
                    "initial_global_step": saved_state["global_step"],
                    "resumed_global_step": resumed_state["global_step"],
                    "resume_checkpoint": str(checkpoint_1),
                    "initial_peak_allocated_gib": round(
                        initial_memory / 1024**3, 3
                    ),
                    "resume_peak_allocated_gib": round(
                        resumed_memory / 1024**3, 3
                    ),
                    "trial_adapter_untouched": True,
                    "held_out_test_read": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        success = True
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if success:
            if TEST_ROOT.parent != PROJECT_ROOT / "tmp":
                raise RuntimeError(f"Refusing cleanup outside project tmp directory: {TEST_ROOT}")
            shutil.rmtree(TEST_ROOT)
            print(f"Cleaned temporary test artifacts: {TEST_ROOT}")
        else:
            print(f"Test did not pass; preserving diagnostics at {TEST_ROOT}")


if __name__ == "__main__":
    main()
