"""Model-free safety tests for Adapter 4 training output paths."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.train_recommendation_explanation_lora import (
    DEFAULT_SAVE_STEPS,
    RESUME_CONFIGURATION_KEYS,
    build_parser,
    find_latest_valid_checkpoint,
    positive_int,
    resolve_output_dir,
    resolve_resume_checkpoint,
)


def create_checkpoint(
    output_dir: Path,
    step: int,
    *,
    max_steps: int = 10,
    lora_r: int = 8,
    lora_alpha: int = 16,
) -> Path:
    checkpoint = output_dir / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True)
    for filename in (
        "optimizer.pt",
        "scheduler.pt",
        "training_args.bin",
        "adapter_model.safetensors",
        "rng_state.pth",
    ):
        (checkpoint / filename).write_bytes(b"state")
    (checkpoint / "adapter_config.json").write_text(
        json.dumps({"r": lora_r, "lora_alpha": lora_alpha}),
        encoding="utf-8",
    )
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "max_steps": max_steps}),
        encoding="utf-8",
    )
    return checkpoint


def resume_configuration() -> dict:
    configuration = {key: f"expected-{key}" for key in RESUME_CONFIGURATION_KEYS}
    configuration.update(
        {
            "lora_r": 8,
            "lora_alpha": 16,
            "save_strategy": "steps",
            "save_steps": DEFAULT_SAVE_STEPS,
        }
    )
    return configuration


class TrainingOutputDirectoryTests(unittest.TestCase):
    def test_accepts_a_new_output_directory_without_creating_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "new-adapter"

            resolved = resolve_output_dir(output_dir)

            self.assertEqual(resolved, output_dir.resolve())
            self.assertFalse(output_dir.exists())

    def test_rejects_an_existing_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "existing-adapter"
            output_dir.mkdir()
            marker = output_dir / "preserve.txt"
            marker.write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                resolve_output_dir(output_dir)

            self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


class TrainingCheckpointResumeTests(unittest.TestCase):
    def test_save_interval_defaults_to_200_and_requires_positive_integer(self) -> None:
        self.assertEqual(DEFAULT_SAVE_STEPS, 200)
        self.assertEqual(positive_int("200"), 200)
        args = build_parser().parse_args(["--model-revision", "a" * 40])
        self.assertEqual(args.save_steps, 200)
        args = build_parser().parse_args(
            ["--model-revision", "a" * 40, "--save-steps", "125"]
        )
        self.assertEqual(args.save_steps, 125)
        for value in ("0", "-1", "not-a-number"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    positive_int(value)

    def test_selects_the_latest_valid_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            create_checkpoint(output_dir, 4)
            latest = create_checkpoint(output_dir, 8)

            self.assertEqual(
                find_latest_valid_checkpoint(output_dir, resume_configuration()),
                latest.resolve(),
            )

    def test_discovers_latest_valid_checkpoint_and_skips_invalid_newer_one(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            older = create_checkpoint(output_dir, 4)
            newer = output_dir / "checkpoint-8"
            newer.mkdir()
            (newer / "adapter_config.json").write_text(
                json.dumps({"r": 8, "lora_alpha": 16}),
                encoding="utf-8",
            )
            (newer / "trainer_state.json").write_text(
                json.dumps({"global_step": 8, "max_steps": 10}),
                encoding="utf-8",
            )

            self.assertEqual(find_latest_valid_checkpoint(output_dir), older.resolve())

    def test_skips_checkpoint_with_different_lora_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            older = create_checkpoint(output_dir, 4)
            create_checkpoint(output_dir, 8, lora_r=16, lora_alpha=32)

            self.assertEqual(
                find_latest_valid_checkpoint(output_dir, resume_configuration()),
                older.resolve(),
            )

    def test_rejects_existing_run_without_a_valid_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            (output_dir / "run_manifest.json").write_text(
                json.dumps(resume_configuration()),
                encoding="utf-8",
            )
            marker = output_dir / "partial.txt"
            marker.write_text("preserve", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "no valid Trainer checkpoint"):
                resolve_resume_checkpoint(output_dir, resume_configuration())

            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")

    def test_rejects_resume_when_saved_configuration_differs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            create_checkpoint(output_dir, 4)
            saved_configuration = resume_configuration()
            (output_dir / "run_manifest.json").write_text(
                json.dumps(saved_configuration),
                encoding="utf-8",
            )
            expected_configuration = dict(saved_configuration)
            expected_configuration["training_data_sha256"] = "different-data-hash"

            with self.assertRaisesRegex(ValueError, "training_data_sha256"):
                resolve_resume_checkpoint(output_dir, expected_configuration)

    def test_rejects_resume_when_checkpoint_interval_differs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            create_checkpoint(output_dir, 4)
            saved_configuration = resume_configuration()
            (output_dir / "run_manifest.json").write_text(
                json.dumps(saved_configuration),
                encoding="utf-8",
            )
            expected_configuration = dict(saved_configuration)
            expected_configuration["save_steps"] = 100

            with self.assertRaisesRegex(ValueError, "save_steps"):
                resolve_resume_checkpoint(output_dir, expected_configuration)

    def test_refuses_to_resume_into_protected_trial_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "trial"
            output_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "protected trial adapter"):
                resolve_resume_checkpoint(
                    output_dir,
                    resume_configuration(),
                    protected_output_dir=output_dir,
                )

    def test_refuses_new_output_inside_protected_trial_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            trial_dir = Path(temporary_directory) / "trial"
            trial_dir.mkdir()
            nested_output = trial_dir / "new-run"

            with self.assertRaisesRegex(ValueError, "protected trial adapter"):
                resolve_output_dir(nested_output, protected_output_dir=trial_dir)
            self.assertFalse(nested_output.exists())

    def test_rejects_resume_from_latest_completed_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            completed_checkpoint = create_checkpoint(output_dir, 10, max_steps=10)
            (output_dir / "run_manifest.json").write_text(
                json.dumps(resume_configuration()),
                encoding="utf-8",
            )

            self.assertEqual(
                find_latest_valid_checkpoint(output_dir),
                completed_checkpoint.resolve(),
            )
            with self.assertRaisesRegex(ValueError, "already completed"):
                resolve_resume_checkpoint(output_dir, resume_configuration())


if __name__ == "__main__":
    unittest.main()
