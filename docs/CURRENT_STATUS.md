# Current implementation — 2026-09-10

This document supersedes the implementation-status claims in the original August plans.

## Implemented

- Local React application and Express/MongoDB backend with locked dependencies.
- macOS/Linux setup, checksummed model downloads, process startup/status/shutdown.
- Base Qwen inference with model identity verification and one bounded copy retry.
- Strict copy schema, constrained vocabulary, principal product identity, category-aware
  material checks, and regression tests for the defects identified in the audit.
- Text/image candidate extraction with editable fields and explicit human confirmation.
  Raw uploaded images are not persisted in the database.
- Optional image-copy mode for title, description, and an editable intended-audience
  suggestion; this is separate from the existing photo-copy mode and also never persists
  the uploaded image.
- Saved drafts, validated editing, explicit approval, revision conflicts, JSON download,
  paginated generation history, and approval-only recommendation eligibility.
- Extractive review summaries with exact source attribution and persistence.
- Weighted product-interaction preferences and factual recommendation explanations.
- Python API client and unit, MongoDB integration, live-model and browser test commands.
- Independent service health and specific input, busy, timeout and model failure handling.

## Model artifacts and adapter limitations

Official Qwen base artifacts are pinned in `scripts/model-manifest.json`. The startup
configuration defaults to the base model. The historical checkpoint-450 comparison is
not evidence that fine-tuned weights are installed here. They were absent from this
checkout. The adapter registry continues to reject all unready adapters, including a
`ready` entry whose configured artifact does not exist.

`configure-model.mjs` supports checking and configuring a supplied merged model. The
fine-tuned checkpoint must still be supplied and verified with the live suite before
its deployment can be claimed. Review and recommendation workflows are labeled as
base-model/extractive or deterministic methods, not trained LoRA adapters.

## Evaluation scope

The historical 180-case score measures a templated held-out set. It does not establish
open-ended factual correctness. New regression tests include conflicting materials and
colors, unsupported brands/prices/warranties, valid shoe material fields, unconfirmed
specification claims, schema violations, retry limits, model mismatch, approval state,
stale edits, MongoDB persistence, and recommendation eligibility.

Run commands and inspect `.run/live-verification.json` and `.run/browser-results` for
current-machine evidence. Browser screenshots are `.run/studio-desktop.png` and
`.run/studio-mobile.png`. Live tests deliberately add example generations to history.

## Remaining broader work

- Supply and validate historical fine-tuned model artifacts.
- Train/evaluate the other adapters if learned task specialization is required.
- Broader human-reviewed evaluation across non-templated, diverse real products/reviews.
- Authentication, authorization and operational hardening before remote/multi-user use.
- Storefront functionality only if the project scope expands beyond this content studio.

## Verification on this Mac

- 17 backend unit tests and 5 Python adapter tests passed.
- MongoDB integration suite passed against an isolated disposable database.
- Production frontend build passed.
- Official model and projector SHA-256 checks passed.
- Real inference passed for shirts, pants and shoes, with successful draft persistence.
- Real image extraction passed, with image-only material fields forced to unknown.
- Standard-library Python client successfully checked the running application health.
- Browser workflow passed for generation, saving, invalid-edit rejection, approval,
  review highlights, preference matches, text extraction, and mobile overflow checks.

The app is running locally using the base model; this does not certify historical
fine-tuned weights, which are still absent.
