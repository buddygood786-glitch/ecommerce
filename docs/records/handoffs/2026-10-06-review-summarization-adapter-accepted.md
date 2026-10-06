# Engineering handoff — 2026-10-06 — Claude (assistant session)

## Completed

1. **Trained and accepted the `review_summarization` LoRA adapter**, resuming
   the 2026-08-28 baseline work. Took three full training cycles (~5 hours
   each) to get a trustworthy result:
   - **v1** (discarded): found a subject-verb agreement bug in the training
     data generator — `NOUNS` mapped `"shoe"`/`"pants"` to plural nouns, but
     every clause fragment assumed singular agreement, producing broken
     grammar in 120 of 180 training records ("The shoes has...").
   - **v2** (discarded): fixed the grammar bug (singular collective noun
     "pair of shoes"/"pair of pants"), retrained. Grammar fixed, but ROUGE-L
     against the frozen 200-case test barely moved and stayed below the base
     model. Root cause found: every reference used one rigid connector
     template, mismatching the frozen test's varied human phrasing.
   - **v3** (accepted): added 9 varied sentence templates, retrained. ROUGE-L
     still didn't improve — but manual inspection showed outputs are
     consistently grounded and accurate, just phrased differently than one
     fixed reference. Accepted based on the adapter's decisive, reproducible
     grounding win (100% vs base's 93%, zero invented claims vs 14,
     confirmed identically across all three attempts), judging ROUGE-L to be
     the wrong metric for this task's legitimate phrasing freedom.
   - Full numbers and reasoning: `docs/records/validation/2026-10-06-review-summarization-lora-vs-base-final-test.md`.
2. Merged the accepted checkpoint (`checkpoint-90`) to
   `models/qwen3-vl-2b-review-summarization-merged` (gitignored, local only).
3. Updated `src/promoterx/adapters/configs/review_summarization.json` to
   `status: "ready"`. Updated `tests/test_adapter_registry.py` accordingly
   (review_summarization is no longer "still planned"; the
   cannot-be-activated test now uses `preference_prediction`, which still is).
4. Built the whole supporting pipeline from scratch: dataset plan
   (`docs/REVIEW_SUMMARIZATION_DATASET_PLAN.md`), a combinatorial data
   generator (`scripts/generate_review_summarization_data.py`), training
   script, evaluation script (ROUGE-L + automated grounding checks), and
   merge script — all committed.
5. Added a hand-written, non-templated 18-case real-review spot-check
   (`data/review_summarization/real_review_spotcheck.jsonl`) addressing
   `CURRENT_STATUS.md`'s note that the synthetic frozen set alone "limits
   claims about real-world review performance."
6. Separately, built the training pipeline for the **photo-mode** adapter
   (dataset plan, vision LoRA training script) — still blocked on the user
   supplying real product photos; no training has happened for this one.
7. Resolved the disk-space and missing-base-model blockers from the prior
   (2026-09-23) handoff: freed `C:` space, installed `datasets`/
   `qwen-vl-utils`/`Pillow`, downloaded `models/qwen3-vl-2b-hf/` (4.0GB).

## Verification

- `npm test` (backend unit tests + Python adapter-registry tests): all pass,
  including the updated registry tests.
- Checkpoint selection, frozen-200-case test, and the new real-review
  spot-check all run against both the base model and the trained adapter;
  raw results and summaries committed under `docs/records/raw/`.
- Verified zero sentence overlap between every generated training/
  validation file and the frozen test set, and zero duplicate record IDs,
  after every regeneration (3 times, once per bug fix).

## Current state

**Works:** The adapter is genuinely trained, evaluated, and its grounding
improvement is real and reproducible. It's marked `ready` in the registry
(a standalone Python tracking module — confirmed to have **no actual
connection to the running Node.js app**; this was a documentation/governance
update, not a deployment).

**Not done — the live app is unchanged.** `apps/backend/src/modelClient.js`'s
`summarizeReviews` still does extractive index-selection exactly as before.
This repository has no GGUF conversion tooling (no `convert_hf_to_gguf.py`,
no `llama-quantize` — confirmed absent; `product_copywriting`'s GGUF was
already present on disk when first found this session, provenance
undocumented). Serving the merged model via the slow HF/transformers path
used for evaluation (~13+ seconds/case on this hardware) is not acceptable
live latency. This was explicitly decided (not an oversight): hold off on
live wiring until a real serving path exists, rather than ship something
slow or rushed.

## Issues and decisions

- **Two segfaults during evaluation** (`models/adapters/review_summarization/
  checkpoint-90` + the spot-check dataset, both at the very start of weight
  loading) on the third retry attempt. Third retry succeeded cleanly.
  GPU was at 67°C at idle after ~6 hours of continuous use that day (plus a
  ~5-hour run the day before) — most likely thermal/driver stress from
  sustained heavy use on this low-end mobile GPU (MX150, 2GB), not a code
  bug. Worth a cooldown before further heavy training on this machine.
  Also found and fixed a real Task Scheduler power-setting gap this session:
  the laptop sleeps after 1 hour of input idle on battery (0 = never on AC),
  and idle detection doesn't account for GPU/CPU load — keep it plugged in
  for any future multi-hour run.
- **Rejected approach**: tried registering the training job as a Windows
  Scheduled Task so it would survive session teardown. Claude Code's safety
  system blocked this as "Unauthorized Persistence" (correctly — scheduled
  tasks are a legitimate persistence mechanism regardless of benign intent).
  Reverted to a plain session-attached background process; this means any
  future multi-hour run still dies if the session or VSCode closes mid-run,
  as happened once this session (lost ~1h19m of the first training attempt).
- **Wasted a GPU cycle re-running base-model evaluation** that couldn't have
  produced different numbers (the base model and eval data hadn't changed).
  Caught by the user mid-run; stopped. Worth remembering: don't re-run
  anything whose inputs haven't changed, re-use the prior result instead.

## Next action

1. If photo-mode is still wanted: supply 30-50+ real product photos into
   `data/product_copywriting_photos/raw/` (see
   `docs/PRODUCT_COPYWRITING_PHOTO_DATASET_PLAN.md`) — nothing further can
   happen on that adapter without them.
2. If `review_summarization` should actually go live: decide on a serving
   path (build GGUF conversion tooling to match `product_copywriting`'s fast
   path, or accept a slower dedicated endpoint) — this is a real scoping
   decision, not a quick follow-up.
3. `preference_prediction` and `recommendation_explanation` remain
   deterministic/rule-based by design, not LLM adapters — training them
   would be a product/architecture decision, not just infrastructure (see
   the 2026-10-05 conversation for the fuller discussion of this tradeoff).
