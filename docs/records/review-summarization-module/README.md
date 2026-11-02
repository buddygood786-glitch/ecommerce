# Review Summarization Module — Training & Evaluation Record

This folder is a self-contained copy of everything used to train, evaluate,
and accept the `review_summarization` LoRA adapter, gathered in one place
for review. Nothing here is the primary source of truth (that remains under
`docs/records/` and `data/review_summarization/` in the main repo) — this is
a consolidated, easy-to-browse snapshot of it.

## What the adapter does

Given a product category and a list of short customer reviews, it generates
one grounded natural-language sentence summarizing them (e.g. "The shirt
comes in a navy blue that matches the photos... though it has sleeves that
run a little long..."). Base model: Qwen3-VL-2B-Instruct, fine-tuned with
LoRA. Serves live in the app via a quantized GGUF build on CPU
(~7.6s/request).

## Training data

| File | Records | Purpose |
| --- | ---: | --- |
| `training-data/train.jsonl` | 180 | LoRA fine-tuning |
| `training-data/validation.jsonl` | 30 | Checkpoint selection |
| `training-data/real_review_spotcheck.jsonl` | 18 | Hand-written, non-templated — tests generalization beyond the synthetic generator's own phrasing patterns |

Training data was synthetic, generated combinatorially across shirt/pants/
shoe categories by `scripts/generate_review_summarization_data.py` (not
included in this folder — see the main repo). The frozen 200-case test set
used for final scoring is a separate, disjoint file never seen in training
(`docs/records/raw/2026-08-28-review-summarization-phase1-200/
frozen-test-200.jsonl` in the main repo); sentence-level overlap with
train/validation was checked and confirmed absent after every regeneration.

## It took three training attempts to get a trustworthy result

| Attempt | What happened |
| --- | --- |
| v1 (discarded) | Data generator had a subject-verb agreement bug (plural "shoes"/"pants" nouns paired with singular-agreement verb fragments) — 120 of 180 training records were grammatically broken ("The shoes has..."). Adapter faithfully learned the bug. |
| v2 (discarded) | Fixed the grammar. ROUGE-L barely moved and stayed below the base model. Root cause: every reference sentence used one rigid connector template, which the model dutifully reproduced regardless of input. |
| v3 (accepted) | Added 9 varied sentence templates. ROUGE-L still didn't improve over the base model — see why that's not disqualifying below. |

## Checkpoint selection (v3 training run, validation set, 30 cases)

| Checkpoint | ROUGE-L | Grounded rate |
| --- | ---: | ---: |
| 45 | 0.8833 | 100% |
| **90 (selected)** | **0.8850** | **100%** |
| 135 | 0.8828 | 100% |

All three scored within noise of each other; checkpoint-90 was marginally
highest. Raw per-case predictions: `metrics/v3-checkpoint-selection/`.

## Headline result — base model vs. accepted adapter (frozen 200-case test)

| Metric | Base model | Trained LoRA (checkpoint-90) | Change |
| --- | ---: | ---: | ---: |
| ROUGE-L | 0.4314 | 0.3679 | −0.0635 |
| **Grounded rate** | **93%** | **100%** | **+7 pts** |
| Invented-word count | 14 / 200 | 0 / 200 | −14 |

**Grounded rate** = the automated check for whether every claim in the
output is actually traceable to the source reviews — i.e. no invented
adjectives like "comfortable" or "durable" that no review actually said, and
no off-category nouns. This is the metric the adapter was accepted on.

**Spot-check (18 hand-written, natural-phrasing reviews — not synthetic):**

| Metric | Base model | Trained LoRA |
| --- | ---: | ---: |
| ROUGE-L | 0.5133 | 0.5081 |
| Grounded rate | 100% | 100% |

Raw per-case predictions for all of the above:
`metrics/base-model/`, `metrics/v2-grammar-fixed-discarded/`,
`metrics/v3-final-accepted/`.

## Why ROUGE-L went down but the adapter was still accepted

ROUGE-L measures word/phrase overlap against *one* fixed human reference
sentence per case. Manual inspection showed the adapter's outputs are
consistently accurate and complete — they just restructure the same
grounded facts in a different clause order than that one reference, which
ROUGE-L penalizes regardless of correctness. Example (`shirt-001`):

- Reference: *"Customers found the blue shirt soft with a correct chest fit,
  though the sleeves were slightly long; reviewers also noted comfortable
  cuffs."*
- LoRA output: *"The shirt feels soft during a full workday and has cuffs
  that feel comfortable, though it has sleeves that are slightly long and
  fits correctly on the chest."*

Same facts, same grounding, different ordering. This is a known limitation
of n-gram overlap metrics for abstractive tasks with legitimate phrasing
freedom — not evidence the adapter got worse. The decisive evidence for
acceptance is that grounding accuracy improved identically and
reproducibly across all three independent training attempts (93% → 100%,
every time), while ROUGE-L stayed flat-to-declining despite two real,
unrelated data-quality fixes in between. That pattern argues ROUGE-L isn't
measuring a real deficiency here — grounding is the metric that actually
moved with quality.

## Full detail

- `full-validation-report.md` — the complete evaluation writeup (scope,
  controls, methodology, all numbers, reasoning)
- `full-engineering-handoff.md` — the engineering handoff log (what was
  built, issues hit during training, decisions made, what's still open)
