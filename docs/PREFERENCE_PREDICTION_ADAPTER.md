# Purchase preference prediction adapter

The `preference_prediction` adapter estimates a 0.0–1.0 preference score for
one candidate product using a customer's preceding `view`, `like`, and
`purchase` events and the supplied product facts. The score is a model output,
not a guaranteed purchase probability. Recommendation explanations are a
separate task.

## Current integration boundary

The registered adapter lives at `src/promoterx/adapters/configs/preference_prediction.json`.
Training and evaluation are offline Python workflows. They do not change the
live `/api/preferences` route, which continues to use the deterministic
`weighted_interactions` baseline. Registry activation must remain blocked until
an evaluated adapter checkpoint exists; this repository does not include
preference-adapter weights.

## Data and labels

`scripts/prepare_preference_prediction_data.py` creates `train.jsonl`,
`validation.jsonl`, `test.jsonl`, and a checksummed manifest under
`data/preference_prediction/`. By default it uses product-copywriting fact
splits to create explicitly labelled **synthetic** interaction histories and
heuristic similarity scores. Exact product signatures shared across source
splits are excluded. The test split is never training-eligible.

Synthetic scores are development labels, not measured customer preferences.
They must not be presented as evidence of real-world purchase prediction.
`scripts/train_preference_prediction_lora.py` refuses synthetic records unless
`--allow-synthetic` is supplied. For actual histories, export three profile-
disjoint JSONL files, each containing profiles with a string `id` and an
ordered `events` array, and prepare them with:

```powershell
python scripts/prepare_preference_prediction_data.py --recorded-only --train-profiles path\train-profiles.jsonl --validation-profiles path\validation-profiles.jsonl --test-profiles path\test-profiles.jsonl
```

Each event after the first is the candidate and only earlier events form its
history. Its label represents the observed interaction strength (`view` 1/3,
`like` 2/3, `purchase` 1), not a conversion probability. Profile IDs may not
overlap across splits and are hashed in generated examples. Avoid including
personal identifiers or unnecessary sensitive attributes in product/profile
exports.

Each training row contains:

```json
{
  "id": "preference-train-example",
  "task": "preference_prediction",
  "source_type": "synthetic",
  "training_allowed": true,
  "profile_id": "synthetic-profile",
  "interaction_history": [{"action": "purchase", "product": {"category": "headphones", "attributes": {"color": "black"}}}],
  "candidate_product": {"category": "headphones", "attributes": {"color": "blue"}},
  "preference_score": 0.23
}
```

Only the latest 20 interactions and the supported preference attributes are
included in the model prompt; source IDs are not sent to the model.

## Build, train, and evaluate

Run from the repository root with the pinned local Hugging Face base model and
the training dependencies in `requirements.txt`:

```powershell
python scripts/prepare_preference_prediction_data.py
python scripts/train_preference_prediction_lora.py --model-revision <40-character-commit-sha> --allow-synthetic
python scripts/evaluate_preference_prediction_lora.py --adapter models/adapters/preference_prediction --data data/preference_prediction/validation.jsonl --output-dir .run/preference-validation --model-revision <40-character-commit-sha>
python scripts/evaluate_preference_prediction_lora.py --adapter models/adapters/preference_prediction --data data/preference_prediction/test.jsonl --output-dir .run/preference-test --model-revision <40-character-commit-sha>
```

For recorded-interaction datasets, omit `--allow-synthetic` during training.
The training script selects BF16 when the GPU supports it and otherwise uses
FP16, which allows CUDA GPUs such as the Colab T4 to run the QLoRA workflow.
Allow several hours for the complete synthetic dataset on a hosted GPU.

Evaluation reports mean absolute score error and the fraction of predictions
within 0.15 of the target. Compare against `--base-only`; review both synthetic
and independently sourced recorded-interaction results before changing the
registry status. A synthetic-only run is an engineering smoke test, not
acceptance evidence. Export only an approved adapter to
`models/adapters-shared/preference_prediction/`, with `adapter_config.json`,
`adapter_model.safetensors`, tokenizer files, and a README documenting its
base-model revision and evaluation evidence.
