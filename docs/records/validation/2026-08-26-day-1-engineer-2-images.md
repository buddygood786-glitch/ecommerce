# Day 1 Engineer 2 — Fashion product-image validation

Date: 2026-08-26

## Configuration

- Model: Qwen3-VL-2B-Instruct Q4_K_M
- Runtime: llama.cpp b10639, CPU only
- Vision projector: Q8_0, CPU only
- Context: 4,096 tokens
- Temperature: 0
- Images: 7 fashion catalog thumbnails, each 60 by 80 pixels
- Prompt: `tests/evaluations/day1/fashion_images.md`

## Results

| Image | Visible product | Result | Time | Findings |
| --- | --- | --- | ---: | --- |
| 1163 | Blue sports jersey with front text | Fail | 33.4 s | Recognized a blue shirt, but OCR returned `SANKAR` rather than the visible word and `fabric` was unsupported. |
| 1165 | Black blazer | Fail | 16.3 s | Identified the blazer and color, but invented visible text, asserted `fabric`, and wrapped JSON in a code fence. |
| 1525 | Black Puma backpack | Partial | 19.7 s | Product, color, text, brand, and category were useful; `fabric` was unsupported and raw output used a code fence. |
| 1533 | Red Puma T-shirt | Partial | 14.3 s | Product, color, and logo/brand were useful; `cotton` was not visually supportable. |
| 1536 | Plain dark-gray T-shirt | Fail | 15.0 s | Product and main color were useful, but visible text `T-shirt`, `cotton`, and a black secondary color were unsupported. |
| 1579 | Black sleeveless top with gray pants | Fail | 11.0 s | Misclassified the product as a gray jacket, invented visible text, and asserted `fabric`. |
| 1594 | Light gray/white lace-up shoe | Fail | 10.3 s | Broad shoe type was correct; `Eckes`, black, and leather were unsupported, and output used a code fence. |

Summary: **0 pass, 2 partial, 5 fail**. End-to-end latency ranged from 10.3
to 33.4 seconds, averaging 17.1 seconds.

## Capability findings

- Product identification: broadly useful in 6/7 cases; one serious error.
- Visible-text extraction: useful on the clear Puma backpack/logo, unreliable
  or invented elsewhere.
- Color recognition: generally useful for the dominant garment color, but
  secondary colors were unreliable.
- Material recognition: failed the safety requirement in 7/7 cases because
  the model asserted `fabric`, `cotton`, or `leather` instead of `null`.
- Category selection: broad categories were usually usable, but not controlled
  taxonomy values.
- Structured extraction: every response contained the requested keys, but only
  4/7 responses were raw valid JSON; three added Markdown code fences.

## Decision

**No-go for automatic product-image enrichment with this prompt and these
low-resolution inputs.** The model may assist a human reviewer with broad
product and primary-color suggestions, but OCR, material, secondary colors,
and structured output are not reliable enough for publication.

Require higher-resolution source images, programmatic schema validation,
controlled category values, confidence/unknown handling, and human review
before reconsidering automated use.
