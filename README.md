# PromoterX Product Studio

PromoterX is a local AI-powered ecommerce application for product content generation, review summarization, preference-based recommendations, and recommendation explanations.

Users can enter or extract product facts, generate product content, edit and approve drafts, select source-linked review highlights, and receive product recommendations based on recorded preferences.

The project combines a React + Vite frontend, an Express + MongoDB backend, and locally hosted AI models. Its model stack includes Qwen3-VL-2B-Instruct, llama.cpp, and task-specific LoRA adapters.

The application is designed for local development and binds to localhost.

## Run on macOS

### Prerequisites

- Node.js 22.12+ (verified with Node.js 25.8.1)
- Python 3.11+ for verification
- Homebrew
- MongoDB Community Server

An existing MongoDB instance on port `27017` is reused. Otherwise, `dev:up` can start an installed `mongod` using `.run/mongodb`.

### Installation and startup

```sh
npm ci
npm run setup
npm run dev:up
```

Open the application:

**http://localhost:5173**

The setup process:

- Installs application dependencies.
- Creates missing `.env` files without replacing existing ones.
- Downloads approximately 1.55 GB of pinned official model artifacts.
- Verifies downloaded artifacts using SHA-256 hashes.
- Installs llama.cpp on macOS if it is missing.

Linux users should install llama.cpp and MongoDB first, then use the same Node.js commands.

### Development commands

```sh
npm run dev:status
npm run dev:down
```

Logs, process records, screenshots, and live verification reports are stored under `.run/`.

Shutdown only targets processes recorded by this workspace. An existing MongoDB service is left running.

The original Windows PowerShell helpers remain historical references. The supported launcher for this revision is the macOS/Linux Node.js launcher.

## Workflows

### 1. Product studio

- Enter verified product facts for shirts, pants, or shoes.
- Alternatively, extract candidate attributes from a product specification or JPEG, PNG, or WebP image.
- Image uploads support a maximum size of 5 MB.
- Review and correct extracted fields before explicitly confirming them.
- Unknown product attributes remain empty instead of being invented.

### 2. Product generation and approval

- Every successful generation is initially saved as a draft.
- Users can edit generated content and save changes.
- Edited content undergoes the same fact-validation checks.
- Users must explicitly approve content after reviewing it.
- Saving a draft removes its previous approval.
- Revision checks prevent accidental overwrites.
- Approved product content can be downloaded as JSON.

### 3. Review highlights

- Enter between 1 and 20 customer reviews, one review per line.
- The local model selects up to three representative reviews.
- Displayed review quotations remain exact and reference their original sources.

### 4. Preferences and recommendations

- Record product views, likes, and purchases using the current product facts.
- Preference events use weights of 1, 2, and 3 respectively.
- Recommendations use weighted matching of category, color, material, and use case against approved products.
- The recommendation system considers the most recent 100 approved products.
- When Adapter 4 is configured and available, it generates natural-language explanations using supplied preference factors and product evidence.
- If the Adapter 4 service is unavailable, the application can use a deterministic fallback explanation.

## Model state

The default model is the **base model**, with the server alias `promoterx-base`.

The frontend displays the actual server-reported model ID and its configured stage. A model identity mismatch blocks inference.

### Product copywriting

The selected copywriting LoRA checkpoint has historical evaluation reports, but its weights are not included in this repository checkout.

### Adapter 4 — Recommendation-Explanation Generation

Adapter 4 has an implemented LoRA inference service and is integrated with the ecommerce backend.

Its checkpoint is maintained separately and must be configured locally.

The current checkpoint represents an early training trial, not a fully trained production model.

### Other adapters

- Product copywriting and preference prediction remain planned registry adapters.
- Review summarization uses its separately maintained trained checkpoint.
- Adapter 4 handles recommendation-explanation generation.

### Configuring a merged fine-tuned GGUF model

If you have the merged, fine-tuned GGUF file and its expected SHA-256 checksum:

```sh
node scripts/configure-model.mjs --file /absolute/path/to/merged.gguf --sha256 EXPECTED_SHA256
npm run dev:down
npm run dev:up
npm run test:live
```

The configuration script:

- Verifies the supplied model artifact.
- Rejects the official base model as a fine-tuned input.
- Updates the local model configuration.

If only LoRA weights are available, merge them with the matching original Hugging Face checkpoint using:

```sh
scripts/merge_product_copywriting_lora.py
```

Then convert and quantize the merged model using the matching llama.cpp tools.

Model conversion and training require their own dependencies and more memory and disk space than ordinary inference.

## Adapter 4: Recommendation-Explanation Generation

Adapter 4 generates natural-language explanations for recommended products using supplied user preferences and product evidence.

Its purpose is to make recommendation results easier to understand by explaining which supplied preference factors match the recommended product.

### Architecture

| Component | Implementation |
|---|---|
| Base model | Qwen3-VL-2B-Instruct |
| Fine-tuning approach | LoRA (Low-Rank Adaptation) |
| Training quantization | NF4 4-bit |
| Inference | Separate Python HTTP service |
| Backend integration | Node.js / Express |
| Adapter configuration | JSON registry configuration |

### Model artifacts

The base model and Adapter 4 checkpoint are not included in this Git repository. They must be obtained separately.

Expected local directory structure:

```text
models/
├── qwen3-vl-2b-hf/
└── adapters/
    └── recommendation_explanation/
        ├── adapter_config.json
        ├── adapter_model.safetensors
        └── other checkpoint files
```

The base model directory contains the Qwen3-VL-2B-Instruct model files.

The adapter checkpoint directory contains the LoRA configuration and trained adapter weights.

### Configure the checkpoint

The adapter registry uses the environment variable:

`PROMOTERX_RECOMMENDATION_EXPLANATION_ADAPTER`

On Windows PowerShell, set it to the local checkpoint directory:

```powershell
$env:PROMOTERX_RECOMMENDATION_EXPLANATION_ADAPTER = "PATH_TO_ADAPTER_CHECKPOINT"
```

For example:

```powershell
$env:PROMOTERX_RECOMMENDATION_EXPLANATION_ADAPTER = "E:\ecommerce-main\ecommerce-main\models\adapters\recommendation_explanation"
```

The registry reads this variable to resolve the checkpoint location. The checkpoint must exist locally for the adapter to be reported as ready.

### Start the Adapter 4 inference service

From the repository root, start the separate Python inference service:

```powershell
python scripts/infer_recommendation_explanation.py `
  --adapter "PATH_TO_ADAPTER_CHECKPOINT" `
  --model-dir "PATH_TO_BASE_MODEL" `
  --serve --host 127.0.0.1 --port 8090
```

Example using the local model directories:

```powershell
python scripts/infer_recommendation_explanation.py `
  --adapter "E:\ecommerce-main\ecommerce-main\models\adapters\recommendation_explanation" `
  --model-dir "E:\ecommerce-main\ecommerce-main\models\qwen3-vl-2b-hf" `
  --serve --host 127.0.0.1 --port 8090
```

The inference service listens locally on port `8090`.

### Verify inference service health

```powershell
Invoke-RestMethod http://127.0.0.1:8090/health
```

The health endpoint reports the service status, task, and model information.

### Connect Adapter 4 to the ecommerce backend

Configure the following variable in `apps/backend/.env`:

```env
RECOMMENDATION_EXPLANATION_URL=http://127.0.0.1:8090/v1/recommendation-explanations
```

Start the ecommerce backend separately.

The backend communicates with the Python inference service through the configured HTTP endpoint.

### Application API integration

The application exposes the following recommendation endpoints:

**Create or update a preference profile**

```http
POST /api/preferences
```

**Generate product recommendations**

```http
POST /api/recommendations
```

The recommendation workflow uses the recorded preference profile and approved product information.

When Adapter 4 successfully generates an explanation, the response identifies the explanation method as:

```text
recommendation_explanation_lora
```

This identifies that the explanation came from the Adapter 4 LoRA inference service.

### Adapter 4 training configuration

The current adapter uses:

- Base model: Qwen3-VL-2B-Instruct
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target modules: `q_proj`, `k_proj`, `v_proj`, and `o_proj`
- Training quantization: NF4 4-bit with double quantization
- Training precision: BF16

### Training and evaluation status

Adapter 4 implementation, registry configuration, inference-service support, and ecommerce backend integration are complete.

The current checkpoint is an early training-trial artifact, not a fully trained production model.

The training trial reached global step 21. It should not be presented as a completed full training run.

The available synthetic dataset contains:

- 8,280 synthetic training examples.
- 100 synthetic validation examples.
- 623 held-out synthetic test examples.

Previous evaluation used synthetic test data. These results should not be interpreted as verified real-world recommendation quality.

The base model and adapter weights are maintained separately from the Git repository. They must be configured locally before running Adapter 4 inference.

## Verification

Run the following commands from the repository root.

### General tests

```sh
npm test
```

Runs validation, retry, model identity, and adapter registry tests.

### Frontend production build

```sh
npm run build
```

Builds the production frontend.

### Integration tests

```sh
npm run test:integration
```

Uses real MongoDB with an isolated disposable test database and a mocked model.

### Model loading and checksum verification

```sh
python3 tests/test_load.py
```

Verifies the actual runtime and model SHA-256 checksum.

### Live application tests

```sh
npm run test:live
```

Tests the running application with the actual model, including shirts, pants, shoes, and image workflows.

### Browser tests

```sh
npm run test:browser
```

Tests the running application using a fresh headless Chrome browser.

Browser tests require Google Chrome, or the Playwright configuration must be adjusted to use an installed Playwright browser.

Live and browser tests create example records in the application database. Integration tests remove only their uniquely named test database.

Run live and browser tests sequentially because the local model processes one request at a time.

## API and Python client

### Main API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Reports API, MongoDB, model, and readiness states |
| POST | `/api/generations` | Creates generated product content |
| GET | `/api/generations` | Retrieves generation records |
| GET | `/api/generations/:id` | Retrieves a generation by ID |
| PATCH | `/api/generations/:id` | Updates a generation |
| POST | `/api/extractions` | Extracts product information |
| POST | `/api/review-summaries` | Generates review summaries |
| POST | `/api/preferences` | Creates or updates preference profiles |
| POST | `/api/recommendations` | Generates product recommendations |
| GET | `/api/activity` | Retrieves recent review summaries and preference profiles |

### Python client

The standard-library Python client is available at:

```text
src/promoterx/client.py
```

Set `PYTHONPATH=src` to import `PromoterXClient`.

The client supports:

- Product generation.
- Product information extraction.
- Review summaries.
- Preference profiles.
- Product recommendations.
- Draft approval.

It also provides request timeouts and readable error handling.

## Practical limits

PromoterX includes customer-facing ecommerce functionality, including shop, user accounts, cart, checkout, and product reviews.

The application also provides local product-content management and AI-assisted workflows.

Grounding validation is intentionally conservative. It checks supplied vocabulary, required identity facts, and missing attribute labels. It is not proof of semantic correctness.

Human review remains necessary. Legitimate paraphrases may require simpler wording to pass validation.

Copy generation retries a rejected result once. Failed attempts remain in the generation history.

Generated content is not automatically published.

The project should not be treated as a production commerce deployment without separately configuring and verifying payment processing, inventory integrations, security, and hosting.

## Project documentation

Current implementation notes:

[docs/CURRENT_STATUS.md](docs/CURRENT_STATUS.md)

Historical training datasets and reports remain under:

- `data/`
- `sample-data/`
- `docs/records/`

Earlier dated plans describe the project at the time they were written and may not reflect the current implementation.

## Important note

Adapter 4 is implemented and integrated into the ecommerce recommendation workflow. Its current checkpoint is an early training trial. The model artifacts are stored separately and are not part of the Git repository.

The project should be evaluated based on the implemented functionality and the actual verification results, rather than treating planned capabilities or synthetic evaluation results as completed production capabilities.
