"""Evaluate preference-score error on held-out JSONL examples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.preference_prediction import (  # noqa: E402
    PreferenceDatasetError,
    read_jsonl,
    summarize_scores,
)
from promoterx.preference_prediction_model import (  # noqa: E402
    load_model,
    predict_preference,
)

MODEL_DIR = ROOT / "models" / "qwen3-vl-2b-hf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--adapter", help="Adapter checkpoint directory")
    selection.add_argument("--base-only", action="store_true")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        parser.error("--model-revision must be a 40-character commit SHA")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    data_path = Path(args.data)
    output_dir = Path(args.output_dir)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    if not args.overwrite and (results_path.exists() or summary_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite evaluation output in {output_dir}; "
            "choose another --output-dir or pass --overwrite."
        )
    records = read_jsonl(data_path)
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise PreferenceDatasetError(f"No evaluation records found in {data_path}")
    for record in records:
        if record.get("task") != "preference_prediction":
            raise PreferenceDatasetError(
                f"Unexpected task in evaluation record {record.get('id')}"
            )
        target = record.get("preference_score")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or not 0 <= target <= 1:
            raise PreferenceDatasetError(
                f"Invalid preference_score in evaluation record {record.get('id')}"
            )

    model, tokenizer = load_model(
        args.model_dir,
        None if args.base_only else args.adapter,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with results_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, record in enumerate(records, start=1):
            prediction = predict_preference(model, tokenizer, record)
            result = {
                "id": record["id"],
                "source_type": record["source_type"],
                "target": record["preference_score"],
                "prediction": prediction,
                "absolute_error": round(abs(prediction - record["preference_score"]), 4),
            }
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"[{index}/{len(records)}] {record['id']} "
                f"target={result['target']:.3f} prediction={prediction:.3f}"
            )

    summary = {
        "adapter": args.adapter or "base",
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "base_model_revision": args.model_revision,
        "data": str(data_path),
        "source_type": sorted({record["source_type"] for record in records}),
        **summarize_scores(results),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
