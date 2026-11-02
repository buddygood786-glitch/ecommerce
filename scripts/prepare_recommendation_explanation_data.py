"""Build grounded Adapter 4 examples from recorded profiles or synthetic product data."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.recommendation_explanation import (  # noqa: E402
    prepare_datasets,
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
        "--train-products",
        default="data/product_copywriting/train.jsonl",
        help="Product-facts training split",
    )
    parser.add_argument(
        "--validation-products",
        default="data/product_copywriting/validation.jsonl",
        help="Product-facts validation split",
    )
    parser.add_argument(
        "--test-products",
        help="Product-facts held-out test split (required with --synthetic-only)",
    )
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="Build separately labelled synthetic train, validation, and test splits",
    )
    parser.add_argument(
        "--preferences",
        help="JSONL of exported /api/preferences profiles; each row needs id and events",
    )
    parser.add_argument(
        "--include-synthetic",
        action="store_true",
        help="Add explicitly labelled synthetic profiles derived from product facts",
    )
    parser.add_argument("--output-dir", default="data/recommendation_explanation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--max-candidates-per-profile", type=int, default=20)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing train, validation, and manifest files in output-dir",
    )
    args = parser.parse_args()

    train_path = Path(args.train_products)
    validation_path = Path(args.validation_products)
    if args.synthetic_only:
        if args.preferences or args.include_synthetic:
            parser.error(
                "--synthetic-only cannot be combined with --preferences or "
                "--include-synthetic"
            )
        if not args.test_products:
            parser.error("--test-products is required with --synthetic-only")
        test_path = Path(args.test_products)
        output_dir = Path(args.output_dir)
        outputs = {
            "train.jsonl": output_dir / "train.jsonl",
            "validation.jsonl": output_dir / "validation.jsonl",
            "test.jsonl": output_dir / "test.jsonl",
            "manifest.json": output_dir / "manifest.json",
        }
        existing = [str(path) for path in outputs.values() if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing output(s): "
                + ", ".join(existing)
                + ". Choose another --output-dir."
            )

        datasets, split_report = prepare_synthetic_splits(
            read_jsonl(train_path),
            read_jsonl(validation_path),
            read_jsonl(test_path),
            seed=args.seed,
            max_candidates_per_profile=args.max_candidates_per_profile,
        )
        source_paths = {
            "train_products": train_path,
            "validation_products": validation_path,
            "test_products": test_path,
        }
        for filename in ("train.jsonl", "validation.jsonl", "test.jsonl"):
            write_jsonl(
                outputs[filename],
                datasets[filename.removesuffix(".jsonl")],
            )
        manifest = {
            "task": "recommendation_explanation",
            "generator": "scripts/prepare_recommendation_explanation_data.py",
            "source_type": "synthetic",
            "synthetic_only": True,
            "seed": args.seed,
            "max_candidates_per_profile": args.max_candidates_per_profile,
            "cross_split_shared_signature_policy": "exclude from every split",
            "signature_fields": ["category", "color", "material", "use_case"],
            "categories": sorted(
                {
                    record["category"]
                    for split_records in datasets.values()
                    for record in split_records
                }
            ),
            "splits": split_report,
            "sources": {
                name: {"path": str(path), "sha256": sha256_file(path)}
                for name, path in source_paths.items()
            },
            "outputs": {
                filename: sha256_file(path)
                for filename, path in outputs.items()
                if filename != "manifest.json"
            },
        }
        outputs["manifest.json"].write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "output_dir": str(output_dir),
                    "source_type": "synthetic",
                    "splits": split_report,
                    "categories": manifest["categories"],
                },
                ensure_ascii=False,
            )
        )
        return
    if args.test_products:
        parser.error("--test-products can only be used with --synthetic-only")

    preference_path = Path(args.preferences) if args.preferences else None
    output_dir = Path(args.output_dir)
    outputs = [
        output_dir / "train.jsonl",
        output_dir / "validation.jsonl",
        output_dir / "manifest.json",
    ]
    if not args.overwrite:
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing output(s): "
                + ", ".join(existing)
                + ". Choose another --output-dir or pass --overwrite."
            )

    train_products = read_jsonl(train_path)
    validation_products = read_jsonl(validation_path)
    preference_records = read_jsonl(preference_path) if preference_path else None
    train, validation = prepare_datasets(
        train_products,
        validation_products,
        preference_records,
        include_synthetic=args.include_synthetic,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        max_candidates_per_profile=args.max_candidates_per_profile,
    )

    write_jsonl(outputs[0], train, overwrite=args.overwrite)
    write_jsonl(outputs[1], validation, overwrite=args.overwrite)
    categories = sorted(
        {
            record["category"]
            for record in [*train, *validation]
        }
    )
    manifest = {
        "task": "recommendation_explanation",
        "generator": "scripts/prepare_recommendation_explanation_data.py",
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "max_candidates_per_profile": args.max_candidates_per_profile,
        "include_synthetic": args.include_synthetic,
        "categories": categories,
        "train_records": len(train),
        "validation_records": len(validation),
        "train_synthetic_records": sum(row["source_type"] == "synthetic" for row in train),
        "validation_synthetic_records": sum(
            row["source_type"] == "synthetic" for row in validation
        ),
        "sources": {
            str(train_path): sha256_file(train_path),
            str(validation_path): sha256_file(validation_path),
        },
        "preference_source": (
            {str(preference_path): sha256_file(preference_path)}
            if preference_path
            else None
        ),
        "outputs": {
            "train.jsonl": sha256_file(outputs[0]),
            "validation.jsonl": sha256_file(outputs[1]),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs[2].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "train_records": len(train),
                "validation_records": len(validation),
                "synthetic_records": manifest["train_synthetic_records"]
                + manifest["validation_synthetic_records"],
                "categories": categories,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
