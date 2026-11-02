# Product-copywriting dataset plan

This is the shared working agreement for the three-person dataset team.

## Objective

Create one combined dataset for supervised LoRA training of the PromoterX `product_copywriting` adapter. It will generate grounded product titles and descriptions for shirts, pants, and shoes. Categories are inputs to one adapter, not separate adapters.

## Assignments and counts

| Person | Category | Training | Validation | Frozen test | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Person 1 | Shirts | 300 | 30 | 60 | 390 |
| Person 2 | Pants | 300 | 30 | 60 | 390 |
| Person 3 | Shoes | 300 | 30 | 60 | 390 |
| Combined | All | 900 | 90 | 180 | 1,170 |

Audience distribution for every category:

| Split | Men | Women | Unisex | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 120 | 120 | 60 | 300 |
| Validation | 10 | 10 | 10 | 30 |
| Frozen test | 20 | 20 | 20 | 60 |

## What each split contains

### Training

Training records teach the adapter. They contain verified product attributes and a human-approved title and description. Only the combined 900 training records may update LoRA weights.

### Validation

Validation records monitor training, compare checkpoints, tune settings, and support early stopping. They must use products and attribute combinations absent from training. They do not directly update model weights.

### Frozen test

Frozen test records provide the fair before-versus-after comparison. Run the base model on them before training, then run the trained LoRA on the identical records with identical settings. Never train on them, use them for prompt tuning, or edit them after baseline testing starts..

## Submission structure

Each person submits three UTF-8 JSONL files:

```text
shirts/
|-- train.jsonl
|-- validation.jsonl
`-- test.jsonl

pants/
|-- train.jsonl
|-- validation.jsonl
`-- test.jsonl

shoes/
|-- train.jsonl
|-- validation.jsonl
`-- test.jsonl
```

JSONL rules:

- One complete JSON object per line.
- No surrounding array, comments, or trailing commas.
- Every line must parse independently.
- Every ID must be unique.
- Use JSON `null` for unknown values, not empty strings.

## Shared record template

```json
{
  "id": "shirt-train-001",
  "task": "product_copywriting",
  "category": "shirt",
  "subcategory": "formal shirt",
  "audience": "men",
  "attributes": {
    "color": "navy blue",
    "material": "cotton",
    "fit": "regular",
    "sleeve": "long sleeve",
    "pattern": "solid",
    "collar": "spread collar",
    "closure": "button",
    "features": [],
    "use_case": "office"
  },
  "output": {
    "title": "Men's Navy Cotton Regular-Fit Formal Shirt",
    "description": "A navy blue cotton formal shirt with a regular fit, long sleeves, a spread collar, and button closure."
  }
}
```

Use the same structure in all splits. Validation and test outputs are approved references, not model-generated answers.

## Person 1: shirts

Training coverage:

| Subcategory | Count |
| --- | ---: |
| Formal shirts | 60 |
| Casual button-down shirts | 60 |
| Polo shirts | 45 |
| Oxford shirts | 35 |
| Flannel shirts | 30 |
| Denim shirts | 25 |
| Linen or summer shirts | 25 |
| Overshirts | 20 |
| Total | 300 |

Vary regular, slim, relaxed, and oversized fits; short, half, long, and sleeveless designs; multiple collar types; solid, striped, checked, printed, and textured patterns; several closures; at least 20 colors or combinations; and office, casual, travel, summer, and layering use cases.

## Person 2: pants

Training coverage:

| Subcategory | Count |
| --- | ---: |
| Jeans | 60 |
| Formal trousers | 55 |
| Chinos | 45 |
| Cargo pants | 40 |
| Joggers | 35 |
| Wide-leg or palazzo pants | 30 |
| Leggings | 20 |
| Shorts | 15 |
| Total | 300 |

Vary slim, straight, regular, relaxed, tapered, and wide-leg fits; low, mid, and high rises; full, ankle, cropped, and short lengths; multiple waistbands, closures, and pocket arrangements; at least 20 colors or combinations; and office, casual, sports, travel, lounge, and outdoor use cases.

Pants attributes may include:

```json
{
  "color": "black",
  "material": "cotton blend",
  "fit": "straight",
  "rise": "mid rise",
  "length": "full length",
  "pattern": "solid",
  "waistband": "belt-loop waistband",
  "closure": "button and zipper",
  "pockets": ["two side pockets"],
  "features": [],
  "use_case": "office"
}
```

## Person 3: shoes

Create 30 training examples for each:

1. Sneakers
2. Running shoes
3. Walking shoes
4. Formal shoes
5. Loafers
6. Boots
7. Sandals
8. Flats
9. Heels
10. Slip-ons

Vary lace-up, slip-on, zipper, buckle, and hook-and-loop closures; round, pointed, square, and open toes; flat, low-heel, high-heel, wedge, and platform designs; at least 20 colors or combinations; and casual, office, sports, walking, outdoor, and occasion use cases. Include materials only when supplied.

Shoe attributes may include:

```json
{
  "color": "black and white",
  "upper_material": "mesh",
  "sole_material": "rubber",
  "closure": "lace-up",
  "toe_shape": "round",
  "heel_type": "flat",
  "pattern": "color block",
  "features": [],
  "use_case": "running"
}
```

## Diversity rules

For every category:

- Approximately 20% of records must contain one or more `null` attributes.
- Approximately 10% must be minimal-input cases.
- Approximately 10% must use difficult or unusual but valid combinations.
- Do not create multiple records by changing only color or wording.
- Use different products and attribute combinations across all splits.
- Include common and less-common subcategories in validation and test.
- Include incomplete and hallucination-prone cases in the frozen test.
- Keep titles concise and descriptions to one or two factual sentences.

## Grounding rules

Outputs may use only information present in the input. Never invent:

- Materials or construction.
- Comfort, cushioning, breathability, or durability.
- Premium-quality or superiority claims.
- Waterproofing or weather resistance.
- Medical, health, or safety benefits.
- Certifications, UV protection, or polarization.
- Brands, prices, discounts, warranty, or availability.

Avoid filler such as “ultimate comfort,” “premium quality,” “built to last,” “perfect for everyone,” and “ideal for every occasion.”

If an attribute is `null`, omit it from the output:

```json
{
  "id": "shoe-train-002",
  "task": "product_copywriting",
  "category": "shoe",
  "subcategory": "slip-ons",
  "audience": "unisex",
  "attributes": {
    "color": "gray",
    "upper_material": null,
    "sole_material": null,
    "closure": "slip-on",
    "toe_shape": null,
    "heel_type": "flat",
    "pattern": "solid",
    "features": [],
    "use_case": "casual"
  },
  "output": {
    "title": "Unisex Gray Casual Slip-On Shoes",
    "description": "Gray casual slip-on shoes with a solid design and flat heel."
  }
}
```

## ID format

```text
shirt-train-001        shirt-validation-001        shirt-test-001
pants-train-001        pants-validation-001        pants-test-001
shoe-train-001         shoe-validation-001         shoe-test-001
```

## Review workflow

1. Each person validates their own JSON, counts, and audience balance.
2. Shirt owner reviews pants; pants owner reviews shoes; shoe owner reviews shirts.
3. Correct unsupported claims and inconsistent labels.
4. Check exact and near-duplicate products.
5. Confirm there is no product overlap between splits.
6. Approve and freeze validation and test files before baseline evaluation.

Creator and reviewer names may be tracked separately. The model does not need that metadata.

## Merge plan

After checks pass, combine category files without changing their records:

```text
data/product_copywriting/
|-- train.jsonl        # 900 records
|-- validation.jsonl   # 90 records
`-- test.jsonl         # 180 frozen records
```

Preserve the original category files for auditing. Never merge test data into training.

## Final checklist

- Exact record counts and audience balance.
- Valid UTF-8 JSONL and unique IDs.
- Correct category, subcategory, and split.
- No duplicates or cross-split product overlap.
- Every output fact is supported by the input.
- Unknown values use `null` and are omitted from outputs.
- No unsupported marketing or safety claims.
- Validation and test references are human-approved.
