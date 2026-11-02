# review_summarization LoRA adapter — accepted checkpoint-90

This is the trained-and-accepted adapter for the `review_summarization`
task — see `docs/records/review-summarization-module/` for the full
training story, metrics, and why checkpoint-90 (not 45 or 135) was
selected. This is a PEFT/LoRA adapter, not a full model: by itself it's
~25MB of weight deltas and does nothing without the base model it was
trained against.

## What you need to use this

1. **The base model**: `Qwen3-VL-2B-Instruct`, in Hugging Face
   `transformers` format (safetensors), not GGUF. The adapter's own
   config references `models/qwen3-vl-2b-hf` — put the base model at
   that same relative path from the repo root, or pass a different path
   to `--base-model` if you adapt the merge script.
2. **This folder's contents** at
   `models/adapters-shared/review_summarization/` (already where you're
   reading this from, if you pulled it from git).

## Using it for inference directly (PEFT)

```python
from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
from peft import PeftModel

base = Qwen3VLForConditionalGeneration.from_pretrained("models/qwen3-vl-2b-hf")
model = PeftModel.from_pretrained(base, "models/adapters-shared/review_summarization")
tokenizer = AutoTokenizer.from_pretrained("models/adapters-shared/review_summarization")
```

## Merging it into a standalone model

`scripts/merge_review_summarization_lora.py` does this (it's what
produced the merged model this project actually serves from):

```
python scripts/merge_review_summarization_lora.py --adapter models/adapters-shared/review_summarization --output-dir models/qwen3-vl-2b-review-summarization-merged
```

## Serving it the way this app does (fast, CPU, llama.cpp)

The live app doesn't load this adapter or the merged model directly --
it serves a quantized GGUF conversion via `llama-server`. After
merging (above), convert with `scripts/convert_to_gguf.ps1` the same
way `docs/records/validation/2026-10-06-review-summarization-lora-vs-base-final-test.md`
("Update 2026-10-07") describes. That GGUF file is what
`apps/backend/src/modelClient.js` actually calls.

## What's deliberately not included here

The raw training output at `models/adapters/review_summarization/`
(gitignored, local-only) also has checkpoints 45 and 135 (not
selected — see the module README for why) and PEFT/Trainer
resume-state files (`optimizer.pt`, `scheduler.pt`, `rng_state.pth`,
`trainer_state.json`, `training_args.bin`) that let training be
resumed from that exact point but aren't needed for inference or
merging. None of that is here on purpose — this folder is only the
5 files actually needed to use the accepted adapter.
