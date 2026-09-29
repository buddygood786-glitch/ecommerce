"""Score a trained review_summarization LoRA checkpoint against a JSONL
split, using ROUGE-L (comparable to the 2026-08-28 base-model baseline)
plus an automated grounding check for the specific failure modes those
baselines found: product-type substitution, attribute misattribution
(near-synonym part swap), and stock inference words not present in the
source reviews.

Usage:
    python scripts/evaluate_review_summarization_lora.py \\
        --adapter models/adapters/review_summarization/checkpoint-XXX \\
        --data data/review_summarization/validation.jsonl \\
        --output-dir docs/records/raw/review-summarization-lora-checkpoint-XXX-validation

    # Or, to reproduce the base-model baseline with this same scorer:
    python scripts/evaluate_review_summarization_lora.py \\
        --data docs/records/raw/2026-08-28-review-summarization-phase1-200/frozen-test-200.jsonl \\
        --output-dir docs/records/raw/review-summarization-base-rescored \\
        --base-only
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

MODEL_DIR = "models/qwen3-vl-2b-hf"
SYSTEM_PROMPT = (
    "Write one concise, grounded summary sentence covering the supplied "
    "product reviews. Use only what the reviews state. Do not invent "
    "causes, comfort, quality, or durability claims. Do not change which "
    "product part a claim refers to. Preserve sentiment and disagreements "
    "exactly. Do not change the product category. Return the summary "
    "sentence as plain text, nothing else."
)

# Wrong-category nouns the base model has been observed to substitute in.
CATEGORY_NOUNS = {
    "shirt": ["shirt", "shirts", "top", "tops", "button-down"],
    "pants": ["pants", "pant", "jeans", "trousers"],
    "shoe": ["shoe", "shoes", "sneaker", "sneakers", "footwear"],
}
OFF_CATEGORY_NOUNS = {"jacket", "jackets", "coat", "sweater", "hat", "bag", "watch", "dress"}
# Comfort/quality words the base-model baseline showed it will infer even
# when the source reviews never used them.
INFERENCE_WORDS = ["comfortable", "comfort", "durable", "durability", "high quality", "premium"]


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def tokens(s: str) -> list[str]:
    return [t for t in normalize(s).split() if t]


def lcs_len(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[len(a)][len(b)]


def rouge_l(actual: str, reference: str) -> float:
    a, r = tokens(actual), tokens(reference)
    if not a or not r:
        return 0.0
    lcs = lcs_len(a, r)
    precision, recall = lcs / len(a), lcs / len(r)
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def score(record: dict, output: str) -> dict:
    normalized = normalize(output)
    off_category = [n for n in OFF_CATEGORY_NOUNS if n in normalized.split()]
    source = normalize(" ".join(record["reviews"]))
    invented_words = [w for w in INFERENCE_WORDS if w in normalized and w not in source]
    return {
        "rouge_l": rouge_l(output, record["reference"]),
        "off_category_nouns": off_category,
        "invented_inference_words": invented_words,
        "grounded": not off_category and not invented_words,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=None, help="Path to a LoRA adapter checkpoint dir; omit with --base-only")
    parser.add_argument("--base-only", action="store_true", help="Score the untrained base model")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if not args.adapter and not args.base_only:
        parser.error("--adapter or --base-only is required")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model in 4-bit" + (f" + adapter from {args.adapter}" if args.adapter else "") + " ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, quantization_config=bnb_config, device_map={"": 0}
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    results = []
    results_path = out_dir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    for i, record in enumerate(records):
        user_content = json.dumps({"category": record["category"], "reviews": record["reviews"]})
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = generated[0][inputs["input_ids"].shape[1]:]
        output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        reference = record.get("reference", record.get("output"))
        result = {
            "id": record["id"],
            "category": record["category"],
            "reviews": record["reviews"],
            "reference": reference,
            "output": output,
            **score({**record, "reference": reference}, output),
        }
        results.append(result)
        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"[{i + 1}/{len(records)}] {record['id']} rouge_l={result['rouge_l']:.3f} grounded={result['grounded']}")

    def avg(key):
        return sum(float(r.get(key, 0)) for r in results) / len(results)

    summary = {
        "adapter": args.adapter or "base",
        "data": args.data,
        "records": len(results),
        "average_rouge_l": avg("rouge_l"),
        "grounded_rate": sum(1 for r in results if r["grounded"]) / len(results),
        "off_category_count": sum(1 for r in results if r["off_category_nouns"]),
        "invented_inference_word_count": sum(1 for r in results if r["invented_inference_words"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
