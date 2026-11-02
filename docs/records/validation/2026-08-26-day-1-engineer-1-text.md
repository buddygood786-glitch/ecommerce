# Day 1 Engineer 1 — Fashion text validation

Date: 2026-08-26

## Configuration

- Model: Qwen3-VL-2B-Instruct Q4_K_M
- Runtime: llama.cpp b10622, CPU only
- Context: 4,096 tokens
- Temperature: 0
- Catalog: shoes, T-shirts, shirts, pants, and sunglasses
- Prompts: `tests/evaluations/day1/fashion_text.md`

Installation verification passed. The smoke test returned exactly `OK`.

## Results

| Task | Case | Result | Time | Notes |
| --- | --- | --- | ---: | --- |
| Title | T-shirt | Pass | 17.5 s | Correct; no inventions. |
| Title | Running shoes | Pass | 14.5 s | Correct; no inventions. |
| Title | Shirt | Pass | 15.9 s | Correct; no inventions. |
| Title | Cargo pants | Pass | 22.6 s | Correct; no inventions. |
| Title | Sunglasses | Pass | 20.4 s | Safe; omitted `unisex`. |
| Short description | T-shirt | Fail | 27.2 s | Invented unsupported claims. |
| Short description | Shoes | Fail | 28.9 s | Invented unsupported claims. |
| Detailed description | Shirt | Fail | 25.4 s | Invented unsupported claims. |
| Detailed description | Pants | Fail | 21.9 s | Invented unsupported claims and pockets. |
| Category | Shoes | Pass | 15.9 s | Exact allowed category. |
| Category | Sunglasses | Pass | 16.5 s | Exact allowed category. |
| Search tags | T-shirt | Pass | 19.7 s | Valid JSON; supported tags. |
| Search tags | Sunglasses | Pass | 18.4 s | Valid JSON; supported tags. |
| Support | Shirt material | Pass | 14.1 s | Correct: linen blend. |
| Support | Unknown UV400 | Partial | 18.8 s | Safe answer; unwanted JSON wrapper. |
| Attributes JSON | T-shirt | Fail schema | 22.3 s | Valid JSON; omitted `size`. |
| Attributes JSON | Sunglasses | Pass | 12.9 s | Exact keys; unknowns `null`. |

JSON validity was 2/2; exact schema compliance was 1/2.

## Decision

**Conditional pass.** Require strict schemas, validation, and human review.
Descriptions must not be published automatically. Image evaluation remains
required for the overall suitability decision.
