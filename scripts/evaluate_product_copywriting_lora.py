"""Score a trained product_copywriting LoRA checkpoint against a JSONL split,
using the identical scoring logic as scripts/evaluate_product_copywriting.mjs
(the base-model baseline scorer), so results are directly comparable.

Usage:
    python scripts/evaluate_product_copywriting_lora.py \\
        --adapter models/adapters/product_copywriting/checkpoint-225 \\
        --data data/product_copywriting/validation.jsonl \\
        --output-dir docs/records/raw/product-copywriting-lora-checkpoint-225-validation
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
    'You generate grounded ecommerce product copy. Use only facts present in the '
    "supplied JSON. Do not invent materials, comfort, durability, waterproofing, "
    "certifications, brands, prices, warranty, or availability. Omit null and "
    "missing attributes. Write one concise factual description sentence. Return "
    'raw JSON only using exactly this schema: {"title":"...","description":"..."}'
)
RISKY_CLAIMS = ["premium", "high quality", "breathable", "comfortable", "durable", "waterproof", "perfect", "ideal", "built to last"]


def normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def tokens(s: str) -> set[str]:
    return {t for t in normalize(s).split() if t}


def token_f1(actual: str, expected: str) -> float:
    a, e = tokens(actual), tokens(expected)
    overlap = len(a & e)
    precision = overlap / len(a) if a else 0
    recall = overlap / len(e) if e else 0
    return 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0


def score(record: dict, output: dict) -> dict:
    combined = normalize(f"{output['title']} {output['description']}")
    values = []
    for v in record["attributes"].values():
        items = v if isinstance(v, list) else [v]
        values.extend(normalize(str(i)) for i in items if i not in (None, ""))
    values = [v for v in values if v]
    covered = sum(1 for v in values if v in combined)
    supplied = normalize(json.dumps(record))
    unsupported = [c for c in RISKY_CLAIMS if c in combined and c not in supplied]
    return {
        "attribute_coverage": covered / len(values) if values else 1.0,
        "title_token_f1": token_f1(output["title"], record["output"]["title"]),
        "description_token_f1": token_f1(output["description"], record["output"]["description"]),
        "unsupported_claims": unsupported,
        "grounded": len(unsupported) == 0,
    }


def parse_output(raw: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object")
    value = json.loads(cleaned[start : end + 1])
    if not isinstance(value.get("title"), str) or not isinstance(value.get("description"), str):
        raise ValueError("wrong schema")
    return {"title": value["title"].strip(), "description": value["description"].strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to a LoRA adapter checkpoint dir")
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base model in 4-bit + adapter from {args.adapter} ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, quantization_config=bnb_config, device_map={"": 0}
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.eval()

    records = [json.loads(line) for line in Path(args.data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]
    results = []
    results_path = out_dir / "results.jsonl"
    results_path.write_text("", encoding="utf-8")

    for i, record in enumerate(records):
        user_content = json.dumps(
            {
                "category": record["category"],
                "subcategory": record["subcategory"],
                "audience": record["audience"],
                "attributes": record["attributes"],
            }
        )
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
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)

        try:
            output = parse_output(raw)
            result = {
                "id": record["id"],
                "input": {"category": record["category"], "subcategory": record["subcategory"], "audience": record["audience"], "attributes": record["attributes"]},
                "reference": record["output"],
                "raw_output": raw,
                "output": output,
                "format_valid": True,
                **score(record, output),
            }
        except Exception as e:
            result = {
                "id": record["id"],
                "input": {"category": record["category"], "subcategory": record["subcategory"], "audience": record["audience"], "attributes": record["attributes"]},
                "reference": record["output"],
                "raw_output": raw,
                "format_valid": False,
                "error": str(e),
                "attribute_coverage": 0,
                "title_token_f1": 0,
                "description_token_f1": 0,
                "unsupported_claims": [],
                "grounded": False,
            }
        results.append(result)
        with results_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"[{i + 1}/{len(records)}] {record['id']} {'ok' if result['format_valid'] else 'failed'}")

    def avg(key):
        return sum(float(r.get(key, 0)) for r in results) / len(results)

    summary = {
        "adapter": args.adapter,
        "data": args.data,
        "records": len(results),
        "format_valid_rate": sum(1 for r in results if r["format_valid"]) / len(results),
        "grounded_rate": sum(1 for r in results if r["grounded"]) / len(results),
        "average_attribute_coverage": avg("attribute_coverage"),
        "average_title_token_f1": avg("title_token_f1"),
        "average_description_token_f1": avg("description_token_f1"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
