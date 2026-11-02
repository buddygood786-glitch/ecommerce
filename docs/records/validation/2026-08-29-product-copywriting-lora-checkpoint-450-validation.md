# Product-copywriting LoRA validation: checkpoint-450 (epoch 2)

Date: 2026-08-29

## Scope and controls

- Base model: Qwen3-VL-2B-Instruct, Hugging Face checkpoint, frozen, loaded in 4-bit (bitsandbytes NF4)
- Adapter: `models/adapters/product_copywriting/checkpoint-450` — LoRA adapter saved at the end of training epoch 2 of 3 (r=8, target modules: q/k/v/o_proj, gate/up/down_proj)
- Training data: `data/product_copywriting/train.jsonl` (900 records), 3 epochs total, LoRA r=8, learning rate 2e-4
- Dataset: `data/product_copywriting/validation.jsonl` — 90 records (30 shirt, 30 pants, 30 shoe), used only to select the best of the 3 epoch checkpoints, never used to update weights
- Runtime: local GPU inference (GTX 1650, 4GB), greedy decoding (`do_sample=False`), `max_new_tokens=160`
- Scorer: `scripts/evaluate_product_copywriting_lora.py`, identical scoring logic to the base-model baseline scorer and to the checkpoint-225 validation run, for direct comparability

## Aggregate results (90/90 records)

| Metric | Base model (baseline) | checkpoint-225 | checkpoint-450 |
| --- | ---: | ---: | ---: |
| Format-valid rate | 100% | 100% | 100% |
| Grounded rate | 44.4% | 100% | 100% |
| Average attribute coverage | 96.2% | 99.7% | **100%** |
| Average title token-F1 | 0.483 | 1.000 | 1.000 |
| Average description token-F1 | 0.694 | 0.992 | **0.996** |

checkpoint-450 is marginally ahead of checkpoint-225: attribute coverage reaches a perfect 100% (up from 99.7%), and description F1 improves slightly (0.996 vs 0.992). Grounding and title F1 were already at ceiling for both.

## Per-category breakdown

| Category | n | Grounded rate | Attribute coverage | Title F1 | Description F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pants | 30 | 100% | 100% | 1.000 | 0.993 |
| Shirt | 30 | 100% | 100% | 1.000 | 0.994 |
| Shoe | 30 | 100% | 100% | 1.000 | **1.000** |

Shoes hit a perfect 1.000 on every metric measured.

## Grounding failures

None. 0/90 records contain any unsupported claim — same as checkpoint-225, the base model's dominant failure mode remains fully eliminated at this checkpoint too.

## Lowest-scoring records

The five lowest description-F1 cases are still all above 0.96 (`pants-validation-013` lowest at 0.964); the five lowest attribute-coverage cases are all a perfect 1.0 — there is effectively no meaningful weak point left in this checkpoint's validation performance.

## Same caveat as checkpoint-225

These are still validation-set scores, not the frozen test set, and remain this strong (near-ceiling across the board) for the same reason flagged in the checkpoint-225 report: the dataset's outputs follow a fairly fixed template, and training loss had already bottomed out near zero by this point. The frozen 180-record test set — never touched during training or validation — remains the deciding comparison for whichever checkpoint is ultimately selected.

Raw per-record inputs, outputs, and scores are preserved in `docs/records/raw/product-copywriting-lora-checkpoint-450-validation/results.jsonl` and `summary.json`.
