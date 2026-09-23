# Product-copywriting LoRA validation: checkpoint-675 (epoch 3, final)

Date: 2026-08-29

## Scope and controls

- Base model: Qwen3-VL-2B-Instruct, Hugging Face checkpoint, frozen, loaded in 4-bit (bitsandbytes NF4)
- Adapter: `models/adapters/product_copywriting/checkpoint-675` — LoRA adapter saved at the end of training epoch 3 of 3, the final checkpoint (r=8, target modules: q/k/v/o_proj, gate/up/down_proj)
- Training data: `data/product_copywriting/train.jsonl` (900 records), 3 epochs total, LoRA r=8, learning rate 2e-4, final training loss ~0.015
- Dataset: `data/product_copywriting/validation.jsonl` — 90 records (30 shirt, 30 pants, 30 shoe), used only to select the best of the 3 epoch checkpoints, never used to update weights
- Runtime: local GPU inference (GTX 1650, 4GB), greedy decoding (`do_sample=False`), `max_new_tokens=160`
- Scorer: `scripts/evaluate_product_copywriting_lora.py`, identical scoring logic across all three checkpoint runs and the base-model baseline

## Aggregate results (90/90 records)

| Metric | Base model (baseline) | checkpoint-225 | checkpoint-450 | checkpoint-675 |
| --- | ---: | ---: | ---: | ---: |
| Format-valid rate | 100% | 100% | 100% | 100% |
| Grounded rate | 44.4% | 100% | 100% | 100% |
| Average attribute coverage | 96.2% | 99.7% | 100% | 100% |
| Average title token-F1 | 0.483 | 1.000 | 1.000 | 1.000 |
| Average description token-F1 | 0.694 | 0.992 | 0.9956 | 0.9953 |

## Per-category breakdown

| Category | n | Grounded rate | Attribute coverage | Title F1 | Description F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pants | 30 | 100% | 100% | 1.000 | 0.993 |
| Shirt | 30 | 100% | 100% | 1.000 | 0.993 |
| Shoe | 30 | 100% | 100% | 1.000 | 1.000 |

## Grounding failures

None. 0/90 records — all three checkpoints have now fully eliminated the base model's dominant failure mode.

## Checkpoint comparison and winner selection

All three checkpoints are effectively tied: identical grounded rate (100%), identical title F1 (1.000), and attribute coverage that reaches 100% by epoch 2 and holds there. The only measurable difference across epochs is description F1, and it is within noise (0.992 → 0.9956 → 0.9953) — checkpoint-450 is marginally highest, checkpoint-675 essentially matches it, checkpoint-225 is marginally behind both.

Per the selection rule (highest grounded rate first, attribute coverage as tiebreaker, further ties broken by description F1): **checkpoint-450 is selected** as the checkpoint to carry forward to the frozen 180-record test set. There is no meaningful evidence that training the full 3 epochs improved anything further over 2 epochs on this validation set — if anything, the marginal edge belongs to the earlier checkpoint, consistent with the model having already converged on this task's fixed template by epoch 2.

## Same caveat as checkpoints 225 and 450

These remain validation-set scores. The near-ceiling numbers across all three checkpoints are consistent with the dataset's fairly deterministic output template and the near-zero training loss reached during training — not yet proof of generalization to genuinely novel attribute combinations. The frozen 180-record test set is the deciding comparison, run next with the selected checkpoint-450.

Raw per-record inputs, outputs, and scores are preserved in `docs/records/raw/product-copywriting-lora-checkpoint-675-validation/results.jsonl` and `summary.json`.
