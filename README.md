# PromoterX Product Studio

A local ecommerce content application: enter or extract product facts, generate copy,
edit and approve drafts, select source-linked review highlights, and recommend approved
products using recorded preferences. React + Vite, Express + MongoDB, Qwen3-VL-2B via
llama.cpp. The application binds to localhost.

## Run on macOS

Prerequisites: Node.js 22.12+ (verified here with Node 25.8.1), Python 3.11+ for verification,
Homebrew, and MongoDB Community Server. An existing MongoDB on port 27017 is reused;
otherwise `dev:up` can start an installed `mongod` using `.run/mongodb`.

```sh
npm ci
npm run setup
npm run dev:up
```

Open **http://localhost:5173**. Setup installs app dependencies, creates missing `.env`
files without replacing existing ones, downloads about 1.55 GB of pinned official model
artifacts, and verifies SHA-256 hashes. On macOS it installs llama.cpp if missing.
Linux users should install llama.cpp and MongoDB first, then use the same Node commands.

```sh
npm run dev:status
npm run dev:down
```

Logs, process records, screenshots, and live verification reports are under `.run/`.
Shutdown only targets processes recorded by this workspace; an existing MongoDB service
is left running. The original Windows PowerShell helpers remain historical references;
the supported launcher for this revision is the macOS/Linux Node launcher.

## Workflows

- **Product studio:** enter verified facts for shirts, pants, or shoes. Alternatively,
  extract candidates from a specification or JPEG/PNG/WebP image (maximum 5 MB), correct
  the fields, and explicitly confirm them. Unknown attributes stay empty.
- **Review and approval:** every successful generation is a draft. Save edits or approve
  the copy after review. Edits undergo the same fact checks. Saving a draft removes its
  prior approval. Revision checks prevent accidental overwrites. Download approved JSON.
- **Review highlights:** enter one review per line (1–20). The local model selects up to
  three representative reviews; displayed quotes are exact and reference their sources.
- **Preferences and matches:** add product views, likes, or purchases from the current
  studio facts. Scores use weights 1, 2, and 3. Recommendations match category, color,
  material, and use case against the most recent 100 approved products. Explanations
  show matching supplied facts. This is a deterministic baseline, not a trained model.

## Model state

The default is the **base model**, with server alias `promoterx-base`. The frontend shows
the actual server-reported model ID and its configured stage. A mismatch blocks inference.
The selected copywriting LoRA checkpoint has historical evaluation reports, but its
weights were not included in this checkout. The four adapter registry entries therefore
remain planned. No trained results are claimed for the new baseline workflows.

If you have the merged, fine-tuned GGUF and its checksum:

```sh
node scripts/configure-model.mjs --file /absolute/path/to/merged.gguf --sha256 EXPECTED_SHA256
npm run dev:down
npm run dev:up
npm run test:live
```

The script verifies the artifact, rejects the official base model as a fine-tuned input,
and updates local configuration. If only LoRA weights are available, merge them with the
matching original Hugging Face checkpoint using `scripts/merge_product_copywriting_lora.py`,
then convert/quantize with the matching llama.cpp tools. Model conversion and training
need their own dependencies and more memory/disk than ordinary inference.

## Verification

```sh
npm test                    # validation, retries, model identity, adapter registry
npm run build               # production frontend build
npm run test:integration     # real MongoDB, isolated disposable test database; mocked model
python3 tests/test_load.py   # actual runtime + model SHA-256 verification
npm run test:live            # running app + actual model, shirts/pants/shoes and image
npm run test:browser         # running app + actual model; fresh headless Chrome
```

Browser tests require Google Chrome, or adjust `playwright.config.mjs` to an installed
Playwright browser. Live/browser tests create example records in the application database;
integration tests remove only their uniquely named test database. Run live and browser
tests sequentially because the local model processes one request at a time.

## API and Python client

- `GET /api/health`: independent API, MongoDB, model and readiness states
- `POST/GET /api/generations`; `GET/PATCH /api/generations/:id`
- `POST /api/extractions`, `/api/review-summaries`, `/api/preferences`, `/api/recommendations`
- `GET /api/activity`: recent review summaries and preference profiles

The standard-library Python client is `src/promoterx/client.py`; set `PYTHONPATH=src` to
import `PromoterXClient`. It exposes generation, extraction, review summaries, preferences,
recommendations, and draft approval with timeouts and readable errors.

## Practical limits

Grounding validation is intentionally conservative: it checks supplied vocabulary,
required identity facts, and missing attribute labels. It is not a proof of semantic
correctness. Review remains necessary, and legitimate paraphrases may need simpler
wording. Copy generation retries a rejected result once; failed attempts remain in history.
The app does not automatically publish content. It has no user accounts or remote access
controls and is intended for a single local operator. A storefront, checkout, payments,
inventory, and orders are outside this content-studio implementation.

Current implementation notes: [docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md).
Historical training datasets and reports remain under `data/`, `sample-data/`, and
`docs/records/`. Earlier dated plans describe the project at those dates, not today's state.
