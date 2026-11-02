# Adapter 4 — Recommendation explanation

Adapter 4 is a text-only QLoRA adapter for `Qwen/Qwen3-VL-2B-Instruct`. It explains
recommendations from exact matches between recorded interaction preferences and confirmed
product facts. It does not rank products or predict a user's preferences. The API keeps
its existing deterministic ranking and explanation unless a local Adapter 4 service is
explicitly configured.

## Current checkout and data limits

- The checked-in product-copywriting data contains product categories, attributes, and
  generated copy; it has no recorded view/like/purchase preference profiles.
- The existing recommendation API creates a preference profile from actual interaction
  events, weighting view/like/purchase as 1/2/3. It matches category, color, material,
  and use case using exact normalized values.
- The checked-in product datasets currently contain shirt, pants, and shoe rows. The
  preparation code discovers categories from input records and does not restrict its
  matching logic to those three categories.
- Synthetic examples are never created by default. `--include-synthetic` creates clearly
  labelled profiles from product attributes; it is suitable for pipeline experiments,
  not for claiming performance on real preferences. The training script requires the
  separate `--allow-synthetic` flag before accepting such records.
- The Hugging Face checkpoint is not present in this checkout. Nothing in the training
  or inference scripts downloads model files automatically.

## Windows environment

The project README's app launcher supports macOS/Linux. For this Windows training
workflow, use the local virtual environment directly. This checkout was validated with
Python 3.13.14, an RTX 5050 Laptop GPU (8,151 MiB, compute capability 12.0), NVIDIA
driver 617.42, PyTorch CUDA 12.8, and bitsandbytes NF4. The GPU operation was a tiny
linear-layer smoke test, not a model load or training run. Eight GiB is constrained for
training; check available VRAM immediately before any run.

Create/activate the environment in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-adapter4.txt
python -m pip check
```

If PowerShell activation is restricted, avoid changing machine policy and use the
interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-adapter4.txt
```

The Adapter 4 requirements file pins the direct package versions validated in this
environment. It deliberately omits `qwen-vl-utils` and Pillow because this adapter does
not process images. It selects a CUDA 12.8 PyTorch wheel; the official bitsandbytes
Windows CUDA 12.8 wheel set includes sm120 support. The CUDA toolkit compiler (`nvcc`)
is not needed for these prebuilt wheels.

The backend and frontend have separate npm lockfiles. For backend tests, install only
the backend dependencies:

```powershell
npm ci --prefix apps/backend
npm --prefix apps/backend test
```

Frontend dependencies are separate and only needed if frontend work is added:

```powershell
npm ci --prefix apps/frontend
npm --prefix apps/frontend run build
```

Do not run `npm run setup` on this Windows setup: the current script is not Windows
compatible and also downloads the app's approximately 1.55 GB GGUF model/projector,
which are not the Hugging Face training checkpoint.

## Obtaining the base checkpoint

The expected local path is `models/qwen3-vl-2b-hf/`. The official model repository
currently reports revision
`89644892e4d85e24eaac8bacfd4f463576704203`; pin the revision so the base model used for
training and inference is reproducible. The checkpoint is multi-gigabyte (the project
handoff reports about 4 GB), so request approval and check available disk before
downloading:

```powershell
.\.venv\Scripts\hf.exe download Qwen/Qwen3-VL-2B-Instruct `
  --revision 89644892e4d85e24eaac8bacfd4f463576704203 `
  --local-dir models/qwen3-vl-2b-hf
```

This command has **not** been run for this task. It requests the pinned revision when
downloading into the specified local directory. The training and evaluation scripts' `--model-revision` argument only validates and
records a 40-character SHA; it does not verify the provenance of files already in
`--model-dir`. The local-only model load
prevents a later automatic download but does not prove that the local files match the
recorded revision. Keep the download output and provenance information, and do not
reuse a pre-existing directory unless you have independently confirmed its source.

## Preparing training data

The preparation helper accepts JSONL with one profile object per line. Its minimal
profile schema requires a non-empty string `id` and an `events` list of 1–100 objects.
Each event requires `action` (`view`, `like`, or `purchase`) and a `product` object
containing a non-empty `category` and an `attributes` object. The helper uses category,
color, material, and use case from those facts. `task` and precomputed `preferences`
are optional and are not used to calculate weights.

The following is a **fictional example of the minimal helper input**, not an actual
profile or training record:

```json
{"id":"fictional-profile-a","events":[{"action":"purchase","product":{"category":"shirt","attributes":{"color":"blue","material":"cotton","use_case":"casual"}}}]}
```

By contrast, the `/api/preferences` endpoint validates each event product using the
application's product-input schema. It requires category, subcategory, audience, an
attributes object, and color (except in photo input mode); action must be `view`, `like`,
or `purchase`. The API returns a profile with `id`, `task: "preference_prediction"`,
`method: "weighted_interactions"`, the validated `events`, computed `preferences`, and
`createdAt` (as well as serialized `_id`). This is a **fictional illustration of an API
export**; its IDs, date, and interactions are invented for documentation only:

```json
{"_id":"507f1f77bcf86cd799439011","id":"507f1f77bcf86cd799439011","task":"preference_prediction","method":"weighted_interactions","events":[{"action":"view","product":{"inputMode":"guided","specification":null,"category":"shirt","subcategory":"casual shirt","audience":"unisex","attributes":{"color":"blue","material":"cotton","fit":null,"pattern":null,"closure":null,"features":[],"use_case":"casual","sleeve":null,"collar":null}}},{"action":"purchase","product":{"inputMode":"guided","specification":null,"category":"shirt","subcategory":"casual shirt","audience":"unisex","attributes":{"color":"blue","material":"cotton","fit":null,"pattern":null,"closure":null,"features":[],"use_case":"casual","sleeve":null,"collar":null}}}],"preferences":[{"field":"category","values":[{"value":"shirt","score":4}]},{"field":"color","values":[{"value":"blue","score":4}]},{"field":"material","values":[{"value":"cotton","score":4}]},{"field":"use_case","values":[{"value":"casual","score":4}]}],"createdAt":"2026-10-20T00:00:00.000Z"}
```

The API weights each `view`, `like`, and `purchase` as 1, 2, and 3 respectively, and
sums the weights for each normalized category/color/material/use-case value. The helper
recomputes those weights from `events`; it does not trust the profile's saved
`preferences`.

With real preference profiles, run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_recommendation_explanation_data.py `
  --preferences data\recommendation_explanation\preferences.jsonl
```

The output is written to the ignored local directory
`data/recommendation_explanation/` (`train.jsonl`, `validation.jsonl`, and a hash/count
manifest). For recorded-profile preparation, at least two distinct profile IDs and at
least one verified example in each split are required. Profiles are split by profile ID
so the same profile ID cannot appear in both splits. **Distinct profile IDs do not prove
distinct users.** The API currently has no user identity field. If several profiles
belong to one person, that person's data could land in both splits and inflate
validation results. Preventing
person-level leakage requires a stable, privacy-appropriate user/group identifier in
the source data and splitting all profiles from the same group together. The current
pipeline cannot perform that grouping. Candidate matches are verified by exact
normalized category/color/material/use_case equality; unmatched candidates are
excluded. Existing files are preserved unless `--overwrite` is explicitly supplied.

If there are no real profiles, the command stops with an explanatory error. For a
legacy pipeline experiment only, the older additive synthetic option can be enabled:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_recommendation_explanation_data.py `
  --include-synthetic
```

Synthetic source profiles and records carry `source_type: "synthetic"`; do not mix them
up with recorded preferences or use them as real-user evaluation evidence. This
legacy option does not produce a held-out test split or exclude shared preference
signatures across splits, so do not use it for split-based training or evaluation.
Use the synthetic-only workflow below for those purposes.

For a separate synthetic-only experiment with three disjoint product source splits, use
the combined product-copywriting files. Do not add the per-contributor copies under
`sample-data/`; their records duplicate the combined dataset. Synthetic profiles are
derived from a product's normalized category, color, material, and use-case signature.
Each is a one-product simulation with heuristic preference scores; no view, like, or
purchase event is represented as real activity.
If that signature appears in more than one source split, all products with that
signature are excluded from every split. This conservative rule preserves the original
train/validation/test boundaries and prevents matching simulated preference signatures
from crossing splits. Each synthetic profile and example is labelled
`source_type: "synthetic"`; the generated references are grounded only in exact
category/color/material/use-case matches to candidate product facts. These are simulated
signals, not genuine interactions or user history.

```powershell
.\.venv\Scripts\python.exe scripts\prepare_recommendation_explanation_data.py `
  --synthetic-only `
  --train-products data\product_copywriting\train.jsonl `
  --validation-products data\product_copywriting\validation.jsonl `
  --test-products data\product_copywriting\test.jsonl `
  --output-dir data\recommendation_explanation_synthetic `
  --seed 42
```

The helper refuses to overwrite existing output files and requires at least one
profile and one verified match example in each of the three splits. It writes
`train.jsonl`, `validation.jsonl`, `test.jsonl`, and `manifest.json`. The manifest
reports source and output hashes plus per-split input and excluded product counts,
unique signatures, usable profile counts, example and verified profile-product match
counts, and verified match-factor counts. If cross-split signature removal leaves a
split insufficient, preparation stops rather than silently weakening the holdout.
Because signatures are deliberately excluded when duplicated across source splits,
some otherwise usable products and examples will be lost.

## Training

Training is manual and is not started by setup. It requires a local checkpoint, a
training split, an exact model revision, and available GPU memory. The script uses NF4
4-bit quantization, double quantization, BF16 compute, gradient checkpointing, batch
size 1, gradient accumulation 4, and rank-16 LoRA by default. It refuses to download
the model or use an existing output directory. `--model-revision` is recorded in the
run manifest but does not attest that the local checkpoint was downloaded from that
revision; the manifest explicitly marks local provenance as unverified. The manifest
also records the training configuration and data hash.

For a real-interaction dataset:

```powershell
.\.venv\Scripts\python.exe scripts\train_recommendation_explanation_lora.py `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203
```

Only for data that intentionally contains synthetic examples, add
`--allow-synthetic`. The dedicated output path is
`models/adapters/recommendation_explanation/`; it does not overlap existing adapters.
The run manifest records the data hash, model revision, hyperparameters, GPU, and
package versions.

For the synthetic-only output, explicitly pass `--allow-synthetic` when training.
This authorizes synthetic records; it does not make them evidence of real-user
performance. Keep synthetic training, validation, and test results clearly labelled
and separate from any future evaluation on genuine, authorized interactions.

When training is explicitly approved and the local model checkpoint is ready, point
the trainer at the generated synthetic training split. The following full-run command
uses rank 8 (alpha 16), three epochs, and a separate output directory so the existing
short-trial adapter remains untouched. The output directory must not already exist:

```powershell
.\.venv\Scripts\python.exe scripts\train_recommendation_explanation_lora.py `
  --data data\recommendation_explanation_synthetic\train.jsonl `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203 `
  --allow-synthetic `
  --epochs 3 `
  --lora-r 8 `
  --save-steps 200 `
  --output-dir models\adapters\recommendation_explanation_full
```

Checkpoints are saved every 200 optimizer steps by default and include Trainer state,
optimizer, scheduler, RNG state, and adapter weights. To stop safely, wait for the
console to show a completed `checkpoint-<step>` save, then press Ctrl+C. An interruption
between saves may require repeating work since the most recent checkpoint; do not
delete or replace the run directory.

To resume, use the same dataset, model revision, epoch count, rank, output directory,
and other training options, then add `--resume`:

```powershell
.\.venv\Scripts\python.exe scripts\train_recommendation_explanation_lora.py `
  --data data\recommendation_explanation_synthetic\train.jsonl `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203 `
  --allow-synthetic `
  --epochs 3 `
  --lora-r 8 `
  --save-steps 200 `
  --output-dir models\adapters\recommendation_explanation_full `
  --resume
```

Resume uses the latest complete checkpoint and passes it to Trainer, which restores
optimizer, scheduler, RNG, and Trainer progress. Before loading the model, the script
checks the saved run manifest against the current dataset path and SHA-256, model
revision, epochs, LoRA settings, sequence length, checkpoint interval, and fixed
training configuration. It refuses to resume when the output directory has no valid
checkpoint, the configuration differs, the run is already complete, or the path is
the protected short-trial adapter. The trial at
`models/adapters/recommendation_explanation/` must remain untouched.

## Evaluation and inference

Evaluation uses the generated validation split. It records ROUGE-L, verified-match
coverage, output length, and a lexical grounding check that permits only verified
preference matches in the explanation. Every verified match must be mentioned; there
can be at most four (category, color, material, use case), which keeps the
one-sentence explanation concise without omitting a match. Other product facts are not
treated as preference evidence.

By default, evaluation accepts only recorded-interaction examples and rejects any
synthetic records in the input. Use `--evaluation-source synthetic` only for an
explicitly synthetic-only dataset. `--evaluation-source all` reports the real and
synthetic groups separately, each with its own sample count and metrics; it never
calculates pooled metrics across the groups. Keep synthetic metrics separate from
real-data validation and deployment decisions.

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_recommendation_explanation_lora.py `
  --adapter models\adapters\recommendation_explanation `
  --data data\recommendation_explanation\validation.jsonl `
  --output-dir docs\records\raw\recommendation-explanation-evaluation `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203
```

To evaluate a synthetic held-out test split, use its separate file and explicitly
select synthetic examples:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_recommendation_explanation_lora.py `
  --adapter models\adapters\recommendation_explanation `
  --data data\recommendation_explanation_synthetic\test.jsonl `
  --output-dir docs\records\raw\recommendation-explanation-synthetic-test `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203 `
  --evaluation-source synthetic
```

This evaluation command requires an already available model and adapter checkpoint;
it is not a dataset-preparation or setup command. Synthetic test results measure
consistency on the synthetic construction only and must not be presented as real-user
recommendation quality.

For a dataset that intentionally contains both source types, opt in to separate metric
groups with `--evaluation-source all`; do not interpret them as a pooled score:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_recommendation_explanation_lora.py `
  --adapter models\adapters\recommendation_explanation `
  --data data\recommendation_explanation\validation.jsonl `
  --output-dir docs\records\raw\recommendation-explanation-all-sources `
  --model-revision 89644892e4d85e24eaac8bacfd4f463576704203 `
  --evaluation-source all
```

A single example can be passed as a JSON or one-line JSONL file to
`scripts/infer_recommendation_explanation.py --input <file> --adapter <checkpoint>`.
Inference is 4-bit and local-only; it will not fetch missing files.

## Optional recommendation API integration

The adapter is kept `planned` until a human reviews evaluation and updates
`src/promoterx/adapters/configs/recommendation_explanation.json` to `ready`. Its
registered weights path is the dedicated Adapter 4 output path. The router rejects the
service while the adapter remains unready or the checkpoint is missing.

After acceptance, start the service in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe scripts\infer_recommendation_explanation.py `
  --serve --adapter models\adapters\recommendation_explanation
```

Then set the API process environment and start the backend in another terminal:

```powershell
$env:RECOMMENDATION_EXPLANATION_URL = 'http://127.0.0.1:8090/v1/recommendation-explanations'
npm --prefix apps/backend run dev
```

The backend only permits a loopback HTTP endpoint for this setting. When unset, the
existing weighted fact-matching explanation is returned unchanged. When configured but
unavailable, the recommendation request reports an explicit service error rather than
silently falling back. Ranking and scores continue to use the current deterministic
matcher; only explanation text is delegated. The optional service binds to loopback and
accepts batches of at most 10 candidates.

## Model-free validation

These tests do not load the checkpoint or require a GPU:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_recommendation_explanation
npm --prefix apps/backend test
```

They cover exact match verification, dynamic categories, deterministic splitting,
synthetic labels/opt-in, output overwrite protection, lexical grounding, and the
feature-gated API behavior. No Adapter 4 training or model inference is claimed by
these checks.
