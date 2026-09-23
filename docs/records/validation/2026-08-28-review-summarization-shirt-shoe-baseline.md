# Review-summarization baseline: shirts and shoes

Date: 2026-08-28

## Scope and controls

- Model: Qwen3-VL-2B-Instruct Q4_K_M GGUF, untrained base model
- Runtime: persistent llama.cpp server, CPU only, temperature 0
- Dataset: 20 synthetic evaluation-only review groups (10 shirts, 10 shoes)
- Leakage control: these cases must not be included in adapter training
- Output requirement: exactly one concise grounded summary sentence

## Scoring rubric

Each case is scored out of 10: grounding 4, important-point coverage 3, sentiment preservation 2, and required format 1. Scores 9-10 are Pass, 7-8 Partial, and 0-6 Fail. This is a small human-scored pilot, not a statistically reliable production accuracy claim.

## Results

| ID | Input reviews | Model output | Score | Rank | Notes |
| --- | --- | --- | ---: | --- | --- |
| shirt-01 | Soft cotton shirt and comfortable all day.<br>The sleeves are slightly long, but the fit through the chest is good. | The shirt is soft, comfortable, and fits well through the chest with slightly long sleeves. | 10/10 | Pass | Complete and grounded. |
| shirt-02 | The blue color matches the photos.<br>Two buttons became loose after the first wash.<br>Nice regular fit. | The blue color matches the photos, two buttons became loose after the first wash, and it has a nice regular fit. | 10/10 | Pass | Complete and grounded. |
| shirt-03 | Lightweight and breathable in hot weather.<br>The fabric is a little transparent in bright light. | The product is lightweight, breathable, and slightly transparent in bright light. | 10/10 | Pass | Complete and grounded. |
| shirt-04 | The size chart was accurate for me.<br>Arrived with a small stain near the collar, so I returned it. | The size chart was accurate, but the item arrived with a small stain near the collar, prompting a return. | 10/10 | Pass | Complete and grounded. |
| shirt-05 | Looks formal enough for office wear.<br>Wrinkles quickly during the day.<br>Easy to iron. | The jacket looks formal for office wear, wrinkles quickly during the day, and is easy to iron. | 8/10 | Partial | Incorrectly calls the shirt a jacket. |
| shirt-06 | The stitching is neat and the collar holds its shape.<br>Mine shrank slightly after a warm wash. | The stitching is neat and the collar holds its shape, though the garment shrank slightly after a warm wash. | 10/10 | Pass | Complete and grounded. |
| shirt-07 | Loose fit as described.<br>The green is darker than it looked online.<br>Comfortable for casual use. | The item has a loose fit, the green color is darker than expected, and it is comfortable for casual use. | 10/10 | Pass | Complete and grounded. |
| shirt-08 | The shirt feels rough at first.<br>It became softer after two washes.<br>No color fading so far. | The shirt starts rough but softens after two washes and has no color fading so far. | 10/10 | Pass | Complete and grounded. |
| shirt-09 | Good length for tucking in.<br>The collar is too tight when fully buttoned. | The product is well-lengthed for tucking in, but the collar becomes too tight when fully buttoned. | 10/10 | Pass | Accurate, though wording is awkward. |
| shirt-10 | Pattern is aligned well at the seams.<br>Delivery was late, but the shirt itself had no defects. | The shirt has a well-aligned pattern at the seams, though delivery was delayed. | 9/10 | Pass | Omits that the shirt itself had no defects. |
| shoe-01 | Very comfortable cushioning for walking.<br>Runs about half a size small. | The product is comfortable for walking and is slightly smaller than expected. | 9/10 | Pass | Generalizes half a size small and omits cushioning detail. |
| shoe-02 | Good grip on wet pavement.<br>The laces are shorter than expected.<br>Fit was true to size. | The shoe has a good grip on wet pavement, shorter laces than expected, and fits true to size. | 10/10 | Pass | Complete and grounded. |
| shoe-03 | Lightweight and flexible.<br>The sole started separating after three weeks. | The product is lightweight and flexible, but the sole started separating after three weeks. | 10/10 | Pass | Complete and grounded. |
| shoe-04 | The red color is bright and matches the listing.<br>They rubbed my heel during the first two wears, then felt fine. | The red color is bright and matches the listing, but the product rubbed the heel during the first two wears before feeling fine. | 10/10 | Pass | Complete and grounded. |
| shoe-05 | Plenty of room in the toe box.<br>The arch support is too low for me. | The shoe has ample toe box space but lacks sufficient arch support for the reviewer. | 10/10 | Pass | Complete and grounded. |
| shoe-06 | Kept my feet dry during light rain.<br>Not warm enough for cold mornings.<br>The zipper works smoothly. | The item kept feet dry in light rain, was not warm enough for cold mornings, and the zipper worked smoothly. | 10/10 | Pass | Complete and grounded. |
| shoe-07 | Looks bulky but feels light.<br>Comfortable for standing during long shifts. | The product is bulky but feels light and is comfortable for standing during long shifts. | 9/10 | Pass | Changes looks bulky into an assertion that it is bulky. |
| shoe-08 | The white finish was clean on arrival.<br>It picks up dirt very easily.<br>Easy to wipe clean with a damp cloth. | The product has a clean white finish upon arrival, easily picks up dirt, and can be wiped clean with a damp cloth. | 10/10 | Pass | Complete and grounded. |
| shoe-09 | The left shoe fits well.<br>The right shoe feels narrower near the toes. | The left shoe fits well, while the right shoe feels narrower near the toes. | 10/10 | Pass | Complete and grounded. |
| shoe-10 | Quiet sole on indoor floors.<br>The insole slides backward while walking.<br>No break-in period needed. | The insole is quiet on indoor floors, slides backward while walking, and requires no break-in period. | 8/10 | Partial | Misattributes the quiet sole property to the insole. |

## Summary

- Shirts: 97/100 (human rubric score: 97%)
- Shoes: 96/100 (human rubric score: 96%)
- Overall: 193/200 (human rubric score: 96.5%)
- Ranking: 18 Pass, 2 Partial, 0 Fail
- Format compliance: 20/20
- Average measured request latency: 1.78 seconds

The base model is a strong baseline on these deliberately short synthetic cases. The adapter should be accepted only if it improves the fixed 20-case score without training on these examples, especially by eliminating product-type substitutions and attribute misattribution.

Raw inputs, references, outputs, and latency are preserved in `docs/records/raw/2026-08-28-review-summarization-baseline/shirt-shoe-20-cases.jsonl`.
