# Product-copywriting LoRA vs. base model: final frozen-test-set comparison

Date: 2026-08-29

## Scope and controls

- Base model: Qwen3-VL-2B-Instruct, Hugging Face checkpoint, frozen, loaded in 4-bit (bitsandbytes NF4)
- Adapter under test: `models/adapters/product_copywriting/checkpoint-450` — selected as the winning checkpoint from the 3-way validation comparison (`docs/records/validation/2026-08-29-product-copywriting-lora-checkpoint-{225,450,675}-validation.md`); tied for best grounded rate and attribute coverage, marginally best description F1
- Dataset: `data/product_copywriting/test.jsonl` — the **same frozen 180-record test set** (60 shirt, 60 pants, 60 shoe) already used for the untrained base-model baseline, run here for the first and only time against this adapter
- Leakage control: this test set was never used for training or checkpoint selection, on either side of the comparison
- Runtime: local GPU inference (GTX 1650, 4GB), greedy decoding (`do_sample=False`), `max_new_tokens=160`
- Scorer: `scripts/evaluate_product_copywriting_lora.py`, using the identical scoring logic as the base-model baseline scorer (`scripts/evaluate_product_copywriting.mjs`) — format validity, grounded rate, attribute coverage, title/description token-F1

## Headline comparison (180/180 records, both sides)

| Metric | Base model | Trained LoRA (checkpoint-450) | Change |
| --- | ---: | ---: | ---: |
| Format-valid rate | 100% | 100% | — |
| **Grounded rate** | **44.4%** | **100%** | **+55.6 pts** |
| Average attribute coverage | 96.2% | 99.9% | +3.7 pts |
| Average title token-F1 | 0.483 | **1.000** | +0.517 |
| Average description token-F1 | 0.694 | 0.995 | +0.301 |

Every metric improved, and the base model's single largest weakness — inventing unsupported marketing language ("comfortable," "perfect," "ideal," etc.) on 100 of 180 records — is **fully eliminated**: 0 of 180 records contain any unsupported claim.

## Per-category breakdown

| Category | n | Grounded rate (base → LoRA) | Attribute coverage (base → LoRA) | Title F1 (base → LoRA) | Description F1 (base → LoRA) |
| --- | ---: | --- | --- | --- | --- |
| Pants | 60 | 41.7% → **100%** | 92.8% → **100%** | 0.506 → **1.000** | 0.703 → **0.993** |
| Shirt | 60 | 45.0% → **100%** | 98.1% → **100%** | 0.582 → **1.000** | 0.696 → **0.993** |
| Shoe | 60 | 46.7% → **100%** | 97.7% → **99.8%** | 0.361 → **1.000** | 0.684 → **0.999** |

Every category improved on every metric. Pants — the base model's weakest category on attribute coverage (92.8%) — sees the largest coverage gain, reaching a perfect 100%. Shoes — the base model's weakest category on title F1 (0.361) — reaches a perfect 1.000 title F1 with the trained adapter.

## Format and grounding failures

- Format failures: 0/180 (unchanged from base model's 100%)
- Grounding failures: 0/180 (down from 100/180, 55.6%, on the base model)

## Lowest-scoring record

Only one record fell noticeably below the others: `shoe-test-022` (attribute coverage 0.889, description F1 0.960). The model wrote "hooked-and-loop closure" instead of the input's "hook-and-loop closure" — a minor word-form variation, not an invented or omitted fact. This is the single weakest case across all 180 test records, and it is a spelling/phrasing nuance rather than a grounding or factual error.

## Conclusion

The trained `product_copywriting` LoRA adapter decisively outperforms the untrained base model on the identical frozen 180-record test set across every measured dimension, most importantly closing the grounding gap that was the base model's core weakness (44.4% → 100%). Training loss bottoming out near zero during training (flagged as a possible overfitting concern in the validation-stage reports) does not appear to have hurt generalization on this held-out set — performance on the frozen test set matches the validation-set performance almost exactly, which is reassuring evidence against pure memorization, though the dataset's fairly deterministic title/description template remains a relevant caveat for how far this result generalizes to more open-ended product copy.

**This is the adapter's first fully-validated result.** Remaining before deployment: merge the adapter into the base model, convert to GGUF, and update the adapter registry status from `planned` to `ready` (`src/promoterx/adapters/configs/product_copywriting.json`) — none of which has been done yet.

Raw per-record inputs, outputs, and scores are preserved in `docs/records/raw/product-copywriting-lora-checkpoint-450-test/results.jsonl` and `summary.json`.
