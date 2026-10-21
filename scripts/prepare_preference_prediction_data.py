"""Prepare explicitly synthetic preference-score train, validation, and test data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.preference_prediction import (
    prepare_recorded_splits,
    prepare_synthetic_splits,
    read_jsonl,
    write_jsonl,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recorded-only",
        action="store_true",
        help="Build profile-disjoint datasets from real ordered interaction exports",
    )
    parser.add_argument("--train-profiles")
    parser.add_argument("--validation-profiles")
    parser.add_argument("--test-profiles")
    parser.add_argument("--train-products", default="data/product_copywriting/train.jsonl")
    parser.add_argument(
        "--validation-products", default="data/product_copywriting/validation.jsonl"
    )
    parser.add_argument("--test-products", default="data/product_copywriting/test.jsonl")
    parser.add_argument("--output-dir", default="data/preference_prediction")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-candidates-per-profile", type=int, default=20)
    args = parser.parse_args()
    if args.max_candidates_per_profile < 1:
        parser.error("--max-candidates-per-profile must be positive")
    profile_args = (
        args.train_profiles,
        args.validation_profiles,
        args.test_profiles,
    )
    if args.recorded_only and not all(profile_args):
        parser.error(
            "--recorded-only requires --train-profiles, --validation-profiles, "
            "and --test-profiles"
        )
    if not args.recorded_only and any(profile_args):
        parser.error("Profile files require --recorded-only")

    if args.recorded_only:
        source_paths = {
            "train_profiles": Path(args.train_profiles),
            "validation_profiles": Path(args.validation_profiles),
            "test_profiles": Path(args.test_profiles),
        }
    else:
        source_paths = {
            "train_products": Path(args.train_products),
            "validation_products": Path(args.validation_products),
            "test_products": Path(args.test_products),
        }
    output_dir = Path(args.output_dir)
    outputs = {
        name: output_dir / f"{name}.jsonl"
        for name in ("train", "validation", "test")
    }
    outputs["manifest"] = output_dir / "manifest.json"
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output(s): "
            + ", ".join(existing)
            + ". Choose another --output-dir."
        )

    if args.recorded_only:
        datasets = prepare_recorded_splits(
            read_jsonl(source_paths["train_profiles"]),
            read_jsonl(source_paths["validation_profiles"]),
            read_jsonl(source_paths["test_profiles"]),
        )
        counts = {split: len(records) for split, records in datasets.items()}
        source_type = "recorded_interactions"
    else:
        datasets, counts = prepare_synthetic_splits(
            read_jsonl(source_paths["train_products"]),
            read_jsonl(source_paths["validation_products"]),
            read_jsonl(source_paths["test_products"]),
            seed=args.seed,
            max_candidates_per_profile=args.max_candidates_per_profile,
        )
        source_type = "synthetic"
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, path in outputs.items():
        if split != "manifest":
            write_jsonl(path, datasets[split])
    manifest = {
        "task": "preference_prediction",
        "generator": "scripts/prepare_preference_prediction_data.py",
        "source_type": source_type,
        "synthetic_only": source_type == "synthetic",
        "label_method": (
            "weighted_attribute_similarity_heuristic"
            if source_type == "synthetic"
            else "observed_action_strength"
        ),
        "seed": args.seed,
        "max_candidates_per_profile": args.max_candidates_per_profile,
        "records_by_split": counts,
        "sources": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in source_paths.items()
        },
        "outputs": {
            split: sha256_file(path)
            for split, path in outputs.items()
            if split != "manifest"
        },
    }
    outputs["manifest"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(output_dir), **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
