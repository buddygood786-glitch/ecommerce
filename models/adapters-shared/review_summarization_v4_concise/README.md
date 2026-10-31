# review_summarization LoRA adapter — v4-concise, checkpoint-135

This supersedes `models/adapters-shared/review_summarization/`
(checkpoint-90). It was retrained from a concise rewrite of the SFT
clause bank in `scripts/generate_review_summarization_data.py`,
fixing a bug where bulk summaries could come out longer than the
source reviews. Checkpoint-135 was selected over 45/90 on validation:
100% grounded, ROUGE-L 0.8538 (highest of the three).

This checkpoint has a known issue: on a real 20-review batching test
it produced one duplicated clause. That's fixed in the next adapter,
`models/adapters-shared/review_summarization_dpo/`, which is DPO-tuned
on top of this one. Keep this one around for reference/rollback, but
prefer the DPO adapter for actual use.

This is a PEFT/LoRA adapter, not a full model: ~25MB of weight deltas,
does nothing without the base model it was trained against.

## What you need to use this

1. **The base model**: `Qwen3-VL-2B-Instruct`, Hugging Face
   `transformers` format (safetensors), not GGUF. Put it at
   `models/qwen3-vl-2b-hf` (or pass `--base-model` to the merge script).
2. This folder's contents, at
   `models/adapters-shared/review_summarization_v4_concise/`.

## Using it for inference directly (PEFT, no GGUF needed)

```python
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
from peft import PeftModel

base = Qwen3VLForConditionalGeneration.from_pretrained("models/qwen3-vl-2b-hf")
model = PeftModel.from_pretrained(base, "models/adapters-shared/review_summarization_v4_concise")
tokenizer = AutoTokenizer.from_pretrained("models/adapters-shared/review_summarization_v4_concise")
```

## Status: not yet wired into the live app

As of this push, the live app still serves the original checkpoint-90
GGUF via `apps/backend/src/modelClient.js`. Merging, GGUF conversion,
and wiring either this adapter or the DPO one into the live app is
intentionally deferred until closer to the demo — see
`models/adapters-shared/review_summarization_dpo/README.md` for the
recommended adapter to deploy when that happens.
