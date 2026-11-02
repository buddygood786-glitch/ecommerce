# PromoterX base-model validation
## Review summarization â€” 200-case Phase 1 baseline

- Frozen synthetic evaluation set: 100 shirt and 100 shoe cases.
- All 200 requests completed; format compliance was 200/200.
- ROUGE-L F1: 0.4375 shirts, 0.4199 shoes, 0.4287 overall.
- Average request latency: 2.982 seconds.
- A difficult 40-case human audit scored 94.75%; this is not a full-set accuracy claim.
- The frozen set is excluded from training and identified by SHA-256 in the full report.
- See docs/records/validation/2026-08-28-review-summarization-phase1-base-200.md.

## Review-summarization pilot — 2026-08-28

- Fixed evaluation-only set: 10 shirt and 10 shoe review groups.
- Result: 18 pass, 2 partial, 0 fail; human rubric score 96.5%.
- Format compliance: 20/20 one-sentence summaries.
- Errors: one shirt was called a jacket; one quiet sole was misattributed to the insole.
- These 20 cases are held out and must not be used for adapter training.
- Full inputs, outputs, scoring, and raw records are under `docs/records/`.

## Lightweight replacement — 2026-08-25

- Model: Qwen3-VL-2B-Instruct
- Language checkpoint: GGUF Q4_K_M (1,107,409,952 bytes)
- Vision projector: GGUF Q8_0 (445,053,216 bytes)
- Runtime: llama.cpp b10622, Windows CPU build
- Context: 4,096 tokens
- GPU offload: disabled for the 2 GB GeForce MX150
- Text smoke test: **Pass** — returned `OK`, exit code 0
- Cold end-to-end text test: 11.3 seconds
- Prompt processing: 39.5 tokens/second
- Product-image test: **No-go for automation** — seven 60x80 fashion images
  produced 0 passes, 2 partials, and 5 failures. Material was invented in 7/7
  cases; raw valid JSON was returned in 4/7 cases. See
  `records/validation/2026-08-26-day-1-engineer-2-images.md`.

The application test scripts now target this replacement. The previous 7B
checkpoint was removed after the replacement passed text inference.

Date: 2026-08-25

## Candidate

- Model: Qwen2.5-VL-7B-Instruct
- Local path: `llms/`
- Checkpoint size: 6,900,397,310 bytes
- Checkpoint format: BitsAndBytes 4-bit (`nf4`)
- Configured source Transformers version: 4.56.1

## Test environment

- Python: 3.11.9
- PyTorch: 2.5.1+cu121
- Transformers: 5.15.1
- Accelerate: 1.14.0
- BitsAndBytes: 0.50.1
- CUDA detected: yes
- Model test placement: CPU (local GPU is too small for this checkpoint)

## Results

| Gate | Result | Notes |
| --- | --- | --- |
| Processor load | Pass | Loaded from local files with offline mode enabled. |
| Quantized model load | Pass | All 729 weight entries loaded. |
| Original chat script | Fail | `.float()` is unsupported for a quantized model. The script was corrected. |
| 24-token CPU decode | Fail performance gate | Exceeded six minutes and was stopped. |
| Minimal decode rerun | Fail environment gate | Process exited without a Python traceback, consistent with system memory pressure. |
| Text output quality | Not evaluated | No completed response was obtained. |
| Image understanding | Not evaluated | Blocked until stable text decoding works. |

## Decision

**Do not freeze or train adapters against this candidate yet.** It is a valid
checkpoint, but it has not passed end-to-end inference, latency, stability, or
multimodal quality gates on the available hardware.

## Required next action

Choose one of these test environments, then rerun the text and image gates:

1. Use a smaller Qwen-VL checkpoint suitable for local development; or
2. Run this 7B checkpoint on a GPU host with sufficient VRAM and a supported
   serving runtime.

After both gates pass, create a base-model lock containing the exact checkpoint
hash, model and processor revisions, runtime versions, quantization settings,
and prompt template. Only then create task-specific LoRA adapters.
