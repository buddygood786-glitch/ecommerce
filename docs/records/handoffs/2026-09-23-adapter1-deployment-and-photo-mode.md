# Engineering handoff — 2026-09-23 — Claude (assistant session)

## Completed

1. **Deployed the trained `product_copywriting` LoRA adapter.** Found the already
   merged and quantized GGUF artifact on disk
   (`models/Qwen3VL-2B-product-copywriting-Q4_K_M/...gguf`), computed and verified
   its SHA-256, and ran `scripts/configure-model.mjs` to point the backend at it.
   `apps/backend/.env` now runs `MODEL_STAGE=fine-tuned` and the running app serves
   the fine-tuned model, confirmed via `/api/health` (`modelInfo.stage: fine-tuned`).

2. **Fixed two grounding-validator false positives** in
   `apps/backend/src/validation.js`, found while running `npm run test:live`
   against the fine-tuned model:
   - `validateMaterialRoles`'s contradiction regex had a fully-optional linking
     clause, so plain list phrasing ("leather upper, rubber sole") was misread as
     a contradiction ("the upper is rubber"). Fixed by requiring an actual linking
     word (`is`/`are`/`made from`/`made of`/`in`) between the role and the material.
   - A separate check flagged any "made from" phrasing as an invented `material`
     attribute without accounting for shoes' `upper_material`/`sole_material`
     fields.

3. **Fixed two Windows portability bugs:**
   - `scripts/dev.mjs`'s `owned()` process-liveness check used Unix-only
     `ps -p PID -o command=`, which errors on Windows/Git Bash and made
     `dev:up`/`dev:down`/`dev:status` always report processes as "stopped" even
     when healthy. Fixed with a `wmic`-based branch for `process.platform ===
     'win32'`.
   - Root `package.json`'s `test` script quoted its Python test pattern
     (`-p 'test_adapter_registry.py'`). npm on Windows runs scripts through
     `cmd.exe`, which doesn't strip single quotes the way bash does, so the
     pattern literally included the quote characters and matched 0 tests —
     silently reporting "OK" every time. Fixed by removing the unnecessary quotes.

4. **Added a new "photo mode"** to product-copy generation
   (`inputMode: 'photo'`): upload a product photo, pick category/audience, and
   the model writes the title/description directly from the image — skipping the
   existing attribute-extraction-and-confirm step. Implemented across
   `validation.js` (new input mode, relaxed requirements), `modelClient.js`
   (`generateFromImage`), `app.js` (routing, `method: 'vision_direct'`, image
   never persisted to Mongo), and `App.jsx` (new UI path with an explicit
   "unverified — review carefully" warning). Drafts still require the same
   human approve/save gate as every other mode; only the automatic
   fact-grounding check is skipped, since there are no confirmed attributes to
   check against.
   - **Known limitation, not fixed**: live-tested this mode against a real photo
     (a red Puma t-shirt) and the model wrote "Puma" into the copy even though
     its system prompt explicitly says not to state a brand. This is a base-model
     instruction-following gap, not a bug in the new code, and it's not something
     the existing adapter was ever trained to prevent — the adapter was trained
     text-only (attributes → copy), never on images. See "Next action" below.

5. **Fixed a real model-response parsing bug** in `summarizeReviews`
   (`apps/backend/src/modelClient.js`), found while running the full Playwright
   browser suite. It was the only model-calling function that didn't pass an
   explicit JSON `schema` to `completeJSON`. Without one, the grammar constraint
   only required "some valid JSON object," so the model would follow valid JSON
   with unrequested explanatory prose, which then got truncated mid-sentence by
   `max_tokens` and broke `JSON.parse`. Fixed by adding the same schema pattern
   already used by the other three model functions — confirmed via raw
   llama-server calls that this makes the model stop cleanly right after the
   JSON object (`finish_reason: "stop"` instead of `"length"`).

6. Also fixed a stale test assertion in `tests/browser/workflow.spec.mjs` that
   hardcoded the old base-model name in the runtime-label check, which broke the
   moment the configured model changed. Now checks for whichever model/stage is
   actually configured.

## Verification

- `npm test` (21 backend unit tests + 5 Python adapter-registry tests): pass
- `npm run build` (frontend production build): pass
- `npm run test:integration` (MongoDB integration suite): pass
- `npm run test:live` (shirt/pants/shoe generation + image extraction against
  the live fine-tuned model): pass
- `npm run test:browser` (Playwright E2E, full studio → review → preferences
  workflow): pass
- Manual live test of the new photo-mode endpoint: succeeds end-to-end
  (HTTP 201, draft created, image not persisted), but surfaced the brand-leak
  limitation above.

## Current state

**Works:**
- Fine-tuned `product_copywriting` adapter is live and verified for the guided,
  description-extraction, and image-extraction-then-confirm flows.
- New photo-direct generation mode works technically and is clearly labeled
  unverified in the UI.
- Full test suite is green.

**Incomplete / open:**
- Photo-mode brand/claim leakage (see above) — not fixed, only documented and
  flagged in the UI.
- The other 3 planned adapters (`review_summarization`, `preference_prediction`,
  `recommendation_explanation`) are still untrained/`planned` in
  `src/promoterx/adapters/configs/`.
- No auth/access control on the app.
- Evaluation is still limited to the templated 180-case frozen test set.

## Files changed

- `apps/backend/src/validation.js` — photo input mode, two grounding-validator
  fixes
- `apps/backend/src/modelClient.js` — `generateFromImage`, `summarizeReviews`
  schema fix
- `apps/backend/src/app.js` — photo-mode routing, PATCH branch for
  ungrounded photo drafts
- `apps/frontend/src/App.jsx` — photo-mode UI
- `scripts/dev.mjs` — Windows-compatible process liveness check
- `package.json` — fixed Python test pattern quoting
- `tests/browser/workflow.spec.mjs` — model-label assertion made
  configuration-agnostic
- `apps/backend/.env` (not tracked, local machine state) — now points at the
  fine-tuned GGUF with `MODEL_STAGE=fine-tuned`

## Issues and decisions

- **Investigated further fine-tuning to fix the photo-mode brand leak.**
  Decided against using public fashion-image datasets: the best structural
  matches (Kaggle "Fashion Product Images" / Myntra, H&M "Personalized Fashion
  Recommendations") were built by scraping real retailers' copyrighted catalog
  photos — risky provenance for training. The one cleanly-licensed option
  (Fashionpedia, CC-BY-4.0) is street-style/celebrity event photography of real
  identifiable people, not clean product shots — a poor stylistic fit and its
  own separate concern. Decision: use real, user-supplied product photos
  instead, once available, following the same human-approved-caption
  methodology as the existing text dataset
  (`docs/PRODUCT_COPYWRITING_DATASET_PLAN.md`).
- **Blocked on machine disk space.** This machine's `C:` drive has 0 GB free,
  which broke `pip install datasets` (needed for training) and even basic
  command output redirection. `D:` has 100GB free but several tools still
  need `C:` space (pip cache, git's temp handling) regardless of `TMPDIR`/
  `PIP_CACHE_DIR` overrides. This needs to be cleared by the user before any
  further training-infrastructure work (base model download, `datasets`
  install, pilot training run) can proceed.

## Next action

1. User: free up space on `C:` (currently 0 GB free).
2. User: collect real product photos (30-50+, shirts/pants/shoes, including
   some with visible brand logos/tags) into
   `data/product_copywriting_photos/raw/` (folder not yet created).
3. Then: install `datasets`, download the base HF model
   (`models/qwen3-vl-2b-hf`, currently absent from this checkout, gitignored),
   draft human-reviewable grounded captions per photo, build a vision-capable
   training script (the existing `scripts/train_product_copywriting_lora.py`
   is text-only and does not feed image tokens to the model), and pilot-test
   whether the 2 GB VRAM GPU (NVIDIA MX150) can actually run the training
   before committing to a full run.
