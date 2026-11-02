# Review-summarization dataset plan

Working notes for building the `review_summarization` LoRA training set,
picking up the line of work from the 2026-08-28 baselines
([validation](records/validation/2026-08-28-review-summarization-phase1-base-200.md),
[20-case pilot](records/validation/2026-08-28-review-summarization-shirt-shoe-baseline.md)).
Those established a frozen 200-case test set and measured the untrained
base model against it (ROUGE-L 0.4287, 94.75% on a 40-case grounding
audit). This plan builds the training set to close that remaining gap —
solo-scale, unlike the three-person
[product_copywriting plan](PRODUCT_COPYWRITING_DATASET_PLAN.md).

## Objective

Train a LoRA that writes one concise, grounded summary sentence from a
group of 2-4 short product reviews, specifically correcting the failure
modes the base-model baselines already surfaced:

- **Product-type substitution** — the 20-case pilot's shirt-05 case
  called the product a "jacket."
- **Attribute misattribution** — shoe-10 attributed a quiet sole to the
  insole.
- **Comfort/quality inference** — Phase 1 noted the model reading
  "lightweight" as "comfortable," or inferring comfort/durability not
  stated.
- **Invented causes** — Phase 1 noted occasional invented shipping
  causes not present in the source reviews.

## Frozen test set: do not touch

`docs/records/raw/2026-08-28-review-summarization-phase1-200/frozen-test-200.jsonl`
is marked `training_allowed:false` and must stay that way. This plan's
training and validation data use an entirely separate sentence bank —
no wording, scenario family, or variant numbering shared with the frozen
set — so a training-set match can never explain a test-set score.

## Record schema

One JSON object per line, matching the frozen test set's field names so
the same tooling can load either file:

```json
{
  "id": "review-train-001",
  "task": "review_summarization",
  "category": "shirt",
  "reviews": [
    "The cotton feels soft against the skin.",
    "The hem sits a little higher than expected."
  ],
  "reference": "The shirt's cotton fabric feels soft, though the hem sits higher than expected.",
  "training_allowed": true
}
```

- `category`: `shirt`, `pants`, or `shoe` — the app's three supported
  categories (the 2026-08-28 baselines only covered shirt/shoe; this
  plan adds pants for parity with `product_copywriting`).
- `reviews`: 2-4 short single-sentence review fragments, matching the
  frozen test set's style.
- `reference`: one grounded sentence. Every noun/claim in it must trace
  to a specific review; nothing may be invented, generalized, or
  reassigned to the wrong garment part.

## Generation method

Records are built by combinatorial template assembly, the same
methodology the frozen test set used (visible from its repeating
`scenario_family`/`variant` structure) — not free LLM generation. This
keeps every reference summary mechanically traceable to its source
sentences, so grounding is true by construction rather than something to
audit after the fact.

Each category has its own bank of independent review-clause pairs (one
"positive/neutral" observation, one "reservation," each with its own
concrete product-part anchor to specifically drill the misattribution
failure mode) plus a bank of product-noun variants (e.g. "shirt,"
"top," "button-down") to drill the substitution failure mode by
sometimes summarizing with a different-but-correct noun than the review
text used, and sometimes deliberately keeping a near-synonym part name
(e.g. reviews mention "insole," reference must not shift that claim to
"sole").

`scripts/generate_review_summarization_data.py` builds `train.jsonl`
(recommended ~180 records: 60 shirt, 60 pants, 60 shoe) and
`validation.jsonl` (~30: 10 each) from these banks, holding out enough
clause/product-noun combinations from training that validation isn't
just a resample of the same pairs.

## Grounding rules

Same spirit as `product_copywriting`'s, applied to summaries:

- State only what a review says. No inferred comfort, quality,
  durability, or cause not present in the text.
- Preserve sentiment exactly — do not soften a complaint or amplify a
  compliment.
- Attribute each claim to the correct, specific part mentioned (not a
  nearby or similar part).
- Use the review's own product-part vocabulary; do not swap "insole"
  for "sole" or similar near-synonyms.
- One sentence, concise, covering every distinct point across the
  review group.

## Evaluation

`scripts/evaluate_review_summarization_lora.py` scores a trained
checkpoint against `validation.jsonl` using the same ROUGE-L metric as
the Phase 1 baseline, plus an automated grounding check for the known
failure patterns (product-noun mismatch against category, and a
fixed list of inference-prone words absent from the source reviews).
Final acceptance still needs a manual audit against the frozen
200-case test set, exactly as Phase 1 did, before any adapter is
marked `ready` in `src/promoterx/adapters/configs/review_summarization.json`.

`data/review_summarization/real_review_spotcheck.jsonl` (18 records, 6
per category, `training_allowed:false`) is a separate, hand-written
check using natural review phrasing instead of the template-assembled
clause banks above — addressing `CURRENT_STATUS.md`'s note that the
templated synthetic set alone "limits claims about real-world review
performance." It deliberately includes multi-reviewer disagreement,
single-review minimal cases, and casual phrasing the template banks
don't produce. Run it through the same evaluation script before
accepting a checkpoint, alongside the frozen 200-case test.
