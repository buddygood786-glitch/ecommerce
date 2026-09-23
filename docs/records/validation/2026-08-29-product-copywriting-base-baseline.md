# Product-copywriting baseline: shirts, pants, shoes

Date: 2026-08-29

## Scope and controls

- Model: Qwen3-VL-2B-Instruct Q4_K_M GGUF, untrained base model (no `product_copywriting` adapter applied)
- Runtime: persistent llama.cpp server, CPU only, temperature 0
- Dataset: frozen `data/product_copywriting/test.jsonl` — 180 records (60 shirt, 60 pants, 60 shoe)
- Leakage control: this is the frozen test split defined in `docs/PRODUCT_COPYWRITING_DATASET_PLAN.md`; it must never be used for training or prompt tuning
- Task: generate a grounded `{"title","description"}` pair from category, subcategory, audience, and attributes only
- Scorer: `scripts/evaluate_product_copywriting.mjs` — full method in that file

## Scoring definitions

- **format_valid** — output parses as the required JSON schema
- **grounded** — output contains none of a fixed risky-phrase list (`premium`, `high quality`, `breathable`, `comfortable`, `durable`, `waterproof`, `perfect`, `ideal`, `built to last`) unless that phrase is also present in the supplied input
- **attribute_coverage** — fraction of the record's non-null input attribute values that appear in the generated title+description
- **title_token_f1` / `description_token_f1`** — token-level F1 between generated text and the human-approved reference

This is an automatic proxy for quality, not a human rubric like the review-summarization pilot. It is strict about invented marketing language by design, per the dataset's grounding rules.

## Aggregate results (180/180 records)

| Metric | Value |
| --- | ---: |
| Format-valid rate | 100% (180/180) |
| Grounded rate | 44.4% (80/180) |
| Average attribute coverage | 96.2% |
| Average title token-F1 | 0.483 |
| Average description token-F1 | 0.694 |

## Per-category breakdown

| Category | n | Grounded rate | Attribute coverage | Title F1 | Description F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pants | 60 | 41.7% | 92.8% | 0.506 | 0.703 |
| Shirt | 60 | 45.0% | 98.1% | 0.582 | 0.696 |
| Shoe | 60 | 46.7% | 97.7% | 0.361 | 0.684 |

Shoes have the lowest title F1 despite comparable attribute coverage — the base model tends to phrase shoe titles very differently from the human reference style even when it includes the right facts. Pants have the lowest attribute coverage of the three categories.

## Grounding failures (100/180 records, 55.6%)

The base model invents unsupported marketing language on more than half of all records. Frequency of each flagged phrase across all 180 outputs:

| Phrase | Occurrences |
| --- | ---: |
| comfortable | 65 |
| perfect | 18 |
| ideal | 18 |
| durable | 10 |
| breathable | 7 |
| premium | 2 |

`comfortable` alone accounts for the majority of grounding failures. Examples:

- `pants-test-001` → title *"Burgundy Cotton Blend Cargo Pants with Elastic Waistband and High Rise Fit"* — description adds `comfortable`, not present in input attributes.
- `pants-test-002` → adds both `comfortable` and `ideal`.
- `pants-test-007` → adds both `breathable` and `comfortable`.

This is the primary quality gap for the trained adapter to close: the grounding rules in the dataset explicitly forbid comfort/durability claims unless supplied, and the untrained base model violates this rule on over half the test set.

## Lowest attribute-coverage records

| ID | Coverage | Generated title |
| --- | ---: | --- |
| pants-test-030 | 0.70 | Sand Cotton Slim Fit Chino Pants with Drawstring Waistband and Button Closure |
| pants-test-037 | 0.73 | Gray Striped Cotton Short Pants with Elastic Waistband and Drawstring Closure |
| pants-test-050 | 0.73 | Maroon Polyester Blend Leggings with Low Rise and Elastic Waistband |
| pants-test-055 | 0.73 | Khaki Linen Blend Wide-Leg Pants with High Rise and Striped Pattern |
| pants-test-007 | 0.78 | Stone Linen Blend Wide-Leg High Rise Pants |

All five lowest-coverage cases are pants, consistent with pants having the lowest category-level attribute coverage above.

## Format failures

None. All 180 records returned parseable JSON matching the required schema (100% format-valid), so no examples to report here.

## Summary

- Attribute coverage and JSON format compliance are already strong on the untrained base model (96.2% and 100% respectively).
- Grounding is the clear weak point: 55.6% of outputs add unsupported comfort/quality language the dataset explicitly prohibits.
- Title phrasing (F1 0.483 overall, 0.361 for shoes) diverges more from the human reference style than description phrasing (F1 0.694).

This is the "before" baseline the trained `product_copywriting` LoRA adapter must beat, primarily on **grounded rate**, with attribute coverage as the secondary criterion, per the agreed checkpoint-selection rule.

Raw per-record inputs, outputs, and scores are preserved in `docs/records/raw/product-copywriting-base-baseline/results.jsonl` and `summary.json`.
