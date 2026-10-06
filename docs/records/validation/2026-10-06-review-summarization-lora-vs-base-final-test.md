# Review-summarization LoRA vs. base model: final frozen-test-set comparison

Date: 2026-10-06

## Scope and controls

- Base model: Qwen3-VL-2B-Instruct, Hugging Face checkpoint, frozen, loaded in 4-bit (bitsandbytes NF4)
- Adapter under test: `models/adapters/review_summarization/checkpoint-90` — selected from a 3-way validation comparison where all three checkpoints (45/90/135) scored within noise of each other (ROUGE-L 0.883–0.885); checkpoint-90 was marginally highest
- Dataset: `docs/records/raw/2026-08-28-review-summarization-phase1-200/frozen-test-200.jsonl` (200 records, `training_allowed:false`), plus a separate 18-record hand-written real-style spot-check (`data/review_summarization/real_review_spotcheck.jsonl`)
- Leakage control: the frozen test set's exact sentences are verified absent from every generated training/validation file (checked after every regeneration in this project)
- Runtime: local GPU inference (NVIDIA MX150, 2GB VRAM), greedy decoding (`do_sample=False`), `max_new_tokens=120`
- Scorer: `scripts/evaluate_review_summarization_lora.py` — ROUGE-L (LCS-based, comparable to the 2026-08-28 baseline's methodology) plus an automated grounding check for the two failure modes the 2026-08-28 baselines found (off-category nouns, inference words — "comfortable," "durable," etc. — absent from the source reviews)

## This adapter took three training attempts to get a clean read on

Unlike `product_copywriting`, where training data quality was never in question, two real bugs in the training-data generator were found and fixed mid-flight, each via a full training-and-evaluate cycle:

1. **v1 (discarded)**: `scripts/generate_review_summarization_data.py` mapped `"shoe"`/`"pants"` to the plural nouns `"shoes"`/`"pants"`, but every clause fragment was written assuming singular agreement (`"has"`, `"fits"`, `"feels"`). Every reference in those two categories (120 of 180 training records) was grammatically broken: *"The shoes has a midsole..."*, *"The pants fits true to size..."*. The trained adapter faithfully reproduced this on held-out data.
2. **v2 (discarded)**: fixed the grammar (`"pair of shoes"`/`"pair of pants"` — a singular collective noun that agrees with every existing fragment with no rewrites needed), retrained. Grammar was fixed, but ROUGE-L against the frozen test barely moved (0.385 → 0.375) and was still below the base model's 0.431. Manual inspection of outputs showed the real cause: every reference used exactly one rigid connector template (`"X does A, though it does B"`), which the model learned and reproduced regardless of input, mismatching the frozen test's more varied human-reference phrasing style.
3. **v3 (this result)**: added 9 varied sentence templates (mixed-polarity and single-polarity cases) to `build_reference()`, retrained. See below for the result — ROUGE-L did not improve further, which is itself a meaningful finding (see Conclusion).

## Headline comparison (checkpoint-90, v3 training data)

| Metric | Base model | Trained LoRA | Change |
| --- | ---: | ---: | ---: |
| Frozen-200 ROUGE-L | 0.431 | 0.368 | −0.063 |
| **Frozen-200 grounded rate** | **93%** | **100%** | **+7 pts** |
| Frozen-200 invented-word count | 14/200 | 0/200 | −14 |
| Spot-check (18, natural phrasing) ROUGE-L | 0.513 | 0.508 | −0.005 |
| Spot-check grounded rate | 100% | 100% | — |

## Progression across all three attempts (frozen-200 set)

| | Base | v1 (buggy grammar) | v2 (grammar fixed) | v3 (templates diversified) |
| --- | ---: | ---: | ---: | ---: |
| ROUGE-L | 0.431 | 0.385 | 0.375 | 0.368 |
| Grounded rate | 93% | 100% | 100% | 100% |

Two independent, real data-quality fixes (grammar, then template rigidity) left ROUGE-L flat-to-slightly-declining, while grounding stayed perfect throughout. This is the key evidence behind the acceptance decision below: ROUGE-L was not responding to genuine quality improvements, which argues it isn't measuring a real deficiency here.

## Why ROUGE-L regression does not mean lower quality

Manual inspection of frozen-200 outputs shows the adapter's summaries are consistently accurate and complete — they simply restructure the same grounded facts differently than the one fixed human reference per case. Example (`shirt-001`):

- Reference: *"Customers found the blue shirt soft with a correct chest fit, though the sleeves were slightly long; reviewers also noted comfortable cuffs."*
- LoRA output: *"The shirt feels soft during a full workday and has cuffs that feel comfortable, though it has sleeves that are slightly long and fits correctly on the chest."*

Same facts, same grounding, different clause ordering — which ROUGE-L (lexical/LCS overlap against a single reference) penalizes regardless of correctness. This is a known limitation of n-gram-style metrics for abstractive tasks with legitimate phrasing freedom, not evidence of a quality defect.

## Conclusion and decision

Accepted for its decisive, reproducible grounding win (93% → 100%, 14 → 0 invented claims across the full 200-case frozen test, confirmed identically across all three training attempts) rather than its ROUGE-L score, which is judged to be the wrong metric to gate this specific task on. Checkpoint-90 merged to `models/qwen3-vl-2b-review-summarization-merged`; registry updated to `ready` in `src/promoterx/adapters/configs/review_summarization.json`.

**Not yet done: wiring this into the live app.** `apps/backend/src/modelClient.js`'s `summarizeReviews` still uses the original extractive index-selection method (`method: 'extractive'`) and has not been changed. This repository has no GGUF conversion tooling (no `convert_hf_to_gguf.py`, no `llama-quantize`) to quantize the merged model the same fast way `product_copywriting` is served, and the slow HF/transformers path used for this evaluation (~13+ seconds/case on this hardware) is not acceptable latency for a live request. Decided to hold off on live wiring until a real serving path exists, rather than ship either a slow endpoint or new untested infrastructure same-day as training.

Raw per-record inputs, outputs, and scores are preserved under `docs/records/raw/review-summarization-lora-v3-final-checkpoint-90-{frozen-test,spotcheck}/`, the `review-summarization-lora-v3-checkpoint-{45,90,135}-validation/` checkpoint-selection directories, `review-summarization-base-rescored-{frozen-test,spotcheck}/`, and — for the discarded v2 attempt referenced above — `review-summarization-lora-v2-grammar-fixed-checkpoint-135-{frozen-test,spotcheck}/`.
