"""Evaluate Adapter 4 explanation quality and lexical grounding on JSONL examples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from promoterx.recommendation_explanation import (  # noqa: E402
    read_jsonl,
    select_evaluation_records,
    score_explanation,
    summarize_evaluation_metrics,
)
from promoterx.recommendation_explanation_model import (  # noqa: E402
    generate_explanation,
    load_model,
)

MODEL_DIR = ROOT / "models" / "qwen3-vl-2b-hf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--adapter", help="Adapter 4 checkpoint directory")
    selection.add_argument("--base-only", action="store_true")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--evaluation-source",
        choices=("real", "synthetic", "all"),
        default="real",
        help=(
            "Evaluate recorded interactions only (default), synthetic only, or both "
            "as separate metric groups"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.model_revision):
        parser.error("--model-revision must be a 40-character commit SHA")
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
        if args.limit < 1:
            parser.error("--limit must be positive")
        records = records[: args.limit]
    if not records:
        raise ValueError(f"No evaluation records found in {data_path}")
    for record in records:
        if record.get("task") != "recommendation_explanation":
            raise ValueError(f"Unexpected task in evaluation record {record.get('id')}")
    records = select_evaluation_records(records, args.evaluation_source)

    model, tokenizer = load_model(
        args.model_dir,
        None if args.base_only else args.adapter,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with results_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, record in enumerate(records, start=1):
            output = generate_explanation(
                model,
                tokenizer,
                record["product"],
                record["matches"],
                max_new_tokens=args.max_new_tokens,
                validate_output=False,
            )
            metrics = score_explanation(record, output)
            result = {
                "id": record["id"],
                "source_type": record["source_type"],
                "category": record["category"],
                "reference": record["reference"],
                "output": output,
                **metrics,
            }
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"[{index}/{len(records)}] {record['id']} "
                f"grounded={metrics['grounded']} "
                f"coverage={metrics['match_coverage']:.3f} "
                f"rouge_l={metrics['rouge_l']:.3f}"
            )

    summary = {
        "adapter": args.adapter or "base",
        "base_model": "Qwen/Qwen3-VL-2B-Instruct",
        "base_model_revision": args.model_revision,
        "data": str(data_path),
        "evaluation_source": args.evaluation_source,
        "records": len(results),
        "metrics_by_source": summarize_evaluation_metrics(results),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
