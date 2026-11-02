# Product-copywriting LoRA validation: checkpoint-225 (epoch 1)

Date: 2026-08-29

## Scope and controls

- Base model: Qwen3-VL-2B-Instruct, Hugging Face checkpoint, frozen, loaded in 4-bit (bitsandbytes NF4)
- Adapter: `models/adapters/product_copywriting/checkpoint-225` — LoRA adapter saved at the end of training epoch 1 of 3 (r=8, target modules: q/k/v/o_proj, gate/up/down_proj)
- Training data: `data/product_copywriting/train.jsonl` (900 records), 3 epochs, LoRA r=8, learning rate 2e-4, final training loss ~0.015 (near-zero — see caveat below)
- Dataset: `data/product_copywriting/validation.jsonl` — 90 records (30 shirt, 30 pants, 30 shoe), used only to select the best of the 3 epoch checkpoints, never used to update weights
- Runtime: local GPU inference (GTX 1650, 4GB), greedy decoding (`do_sample=False`), `max_new_tokens=160`
- Scorer: `scripts/evaluate_product_copywriting_lora.py`, using the identical scoring logic (format validity, grounded rate, attribute coverage, title/description token-F1) as the base-model baseline scorer, so results are directly comparable

## Aggregate results (90/90 records)

| Metric | Base model (baseline) | checkpoint-225 |
| --- | ---: | ---: |
| Format-valid rate | 100% | 100% |
| Grounded rate | 44.4% | **100%** |
| Average attribute coverage | 96.2% | **99.7%** |
| Average title token-F1 | 0.483 | **1.000** |
| Average description token-F1 | 0.694 | **0.992** |

(Base-model figures are from the 180-record frozen test baseline, `docs/records/validation/2026-08-29-product-copywriting-base-baseline.md`; shown here for scale, not a direct apples-to-apples split, since that baseline used the test set and this run uses the validation set.)

## Per-category breakdown

| Category | n | Grounded rate | Attribute coverage | Title F1 | Description F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pants | 30 | 100% | 99.2% | 1.000 | 0.987 |
| Shirt | 30 | 100% | 100% | 1.000 | 0.993 |
| Shoe | 30 | 100% | 100% | 1.000 | 0.997 |

## Grounding failures

None. 0/90 records contain any unsupported claim from the risky-phrase list — a complete elimination of the base model's dominant failure mode (55.6% of base-model outputs on the test set invented unsupported comfort/quality language).

## Lowest-scoring records

Even the lowest attribute-coverage case (`pants-validation-005`, 0.75) still scored a perfect 1.000 title F1. The five lowest title-F1 records are themselves all still perfect 1.000 matches — the generated title is character-for-character identical to the human reference in every one of the 90 validation records checked.

## Important caveat

A **perfect 1.000 title F1 across all 90 validation records**, with exact character-for-character matches, is worth flagging honestly rather than treating as an unambiguous win. Two possible explanations:

1. **Genuine, narrow success**: this dataset's titles follow a fixed, near-deterministic template (`{Audience}'s {Color} {Material} {Fit} {Subcategory}`), so a well-trained adapter could legitimately reproduce the correct title exactly without memorizing specific validation records — it only needs to have learned the template rule itself.
2. **Overfitting / memorization**: the near-zero training loss observed during training (loss values around 0.00001-0.00005 by the final epoch) is consistent with the adapter having memorized the training set very tightly, which raises the question of whether it can handle attribute combinations meaningfully different from anything seen in training.

Validation performance this strong is not, by itself, proof of generalization — it is exactly why the **frozen 180-record test set** (never touched during training or validation, identical to the set already used for the base-model baseline) remains the deciding comparison. This checkpoint is one of three candidates; the final choice and the real "after" number will come from scoring the winning checkpoint against that frozen test set.

Raw per-record inputs, outputs, and scores are preserved in `docs/records/raw/product-copywriting-lora-checkpoint-225-validation/results.jsonl` and `summary.json`.
