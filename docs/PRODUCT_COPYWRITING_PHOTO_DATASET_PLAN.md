# Photo-mode dataset plan

Working notes for building a small LoRA training set for photo-direct
product copy (`inputMode: 'photo'` — see
[apps/backend/src/modelClient.js](../apps/backend/src/modelClient.js)'s
`generateFromImage`). This is a much smaller, single-person effort than
[PRODUCT_COPYWRITING_DATASET_PLAN.md](PRODUCT_COPYWRITING_DATASET_PLAN.md)'s
900-record text dataset — the goal is a first pilot set large enough to
test whether LoRA fine-tuning fixes the known brand/claim-leak problem,
not a production-scale dataset.

## Objective

Teach the adapter to write grounded copy from a product photo alone
(category + audience are given; no confirmed attributes exist to check
facts against), and specifically to stop stating brands, materials, or
claims that are not visually confirmable — the gap the base model has
today (see the 2026-09-23 handoff).

## Photo requirements

- Real product photos — shirts, pants, and shoes, matching the app's
  supported categories.
- Roughly 30-50 photos to start. Include some photos with a visible
  brand logo or tag, since the model needs negative examples showing it
  should describe the item without naming the brand it can see.
- Plain, well-lit product shots (the kind a listing would use) rather
  than lifestyle photos with distracting backgrounds — that matches the
  intended app use case.
- No people, faces, or other identifying content in frame.

## Caption format

One JSONL record per photo in `data/product_copywriting_photos/train.jsonl`
(validation/test splits can follow later once the training set proves out):

```json
{
  "id": "photo-train-001",
  "task": "product_copywriting_photo",
  "category": "shirt",
  "subcategory": "polo shirt",
  "audience": "men",
  "image": "shirt-001.jpg",
  "output": {
    "title": "Men's Red Polo Shirt",
    "description": "A men's red polo shirt with a ribbed collar and short sleeves."
  }
}
```

- `image` is a filename relative to `data/product_copywriting_photos/raw/`.
- `category`/`subcategory`/`audience` are exactly the fields the app sends
  alongside the image at inference time — keep them consistent with what
  a user would actually pick in the UI.
- `subcategory` may be `null`, matching the app (only `category` and
  `audience` are required in photo mode).

## Grounding rules (caption only what the photo actually shows)

Write `output.title`/`output.description` as a human reviewer would judge
the photo, applying the same rules as
[apps/backend/src/modelClient.js](../apps/backend/src/modelClient.js)'s
photo-mode system prompt:

- Never state a brand — even when a visible logo or tag makes it
  obvious. This is the core case this dataset exists to teach.
- Never state price, warranty, certification, medical, or safety claims.
- Never guess material, fabric composition, or measurements that cannot
  actually be seen in the photo (e.g. a photo showing only the outside
  of a shoe cannot support a sole-material claim).
- Omit any detail that is unclear or ambiguous rather than guessing.
- Keep the description to one concise, factual sentence.

## Review

Since this is a small, single-person set, self-review against the
grounding rules above before adding a record: reread the caption next to
the photo and confirm every stated fact is visible in the image, with no
brand name anywhere in title or description.

## Next steps once photos exist

1. Caption each photo into `data/product_copywriting_photos/train.jsonl`.
2. Pilot-run `scripts/train_product_copywriting_photo_lora.py --pilot` to
   confirm the 2GB-VRAM GPU can run a training step at all (start with a
   low `--max-pixels` if it runs out of memory).
3. If the pilot succeeds, run a full training pass and evaluate the
   resulting adapter against the same brand/claim-leak photos that
   exposed the problem.
