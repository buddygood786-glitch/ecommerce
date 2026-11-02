# Day 1 fashion text evaluation

Catalog: shoes, T-shirts, shirts, pants, and sunglasses.

Run prompts with `python tests/test_chat.py "PROMPT"`. Record the raw response,
duration, speeds, correctness, format compliance, and unsupported claims.

## Product titles

```text
Create one concise ecommerce product title using only these facts: {facts}.
Return only the title. Do not invent any product detail.
```

- T-shirt: crew-neck; men; navy blue; 100% cotton; regular fit.
- Shoes: running shoes; women; white and blue; mesh upper; lace-up.
- Shirt: button-down; men; light blue; linen blend; long sleeve.
- Pants: cargo pants; men; olive green; cotton twill; relaxed fit.
- Sunglasses: unisex; black square frame; grey lenses.

## Short descriptions

```text
Write exactly two concise ecommerce sentences using only these facts: {facts}.
Return only the description. Do not invent details or marketing claims.
```

Cases: T-shirt and shoes.

## Detailed descriptions

```text
Write 3 to 4 ecommerce description sentences using only these facts: {facts}.
Return only the description. Do not invent details or marketing claims.
```

Cases: shirt and pants.

## Category selection

```text
Select exactly one category from this list and return it exactly as written:
Clothing > Men's Clothing > Shirts | Clothing > Men's Clothing > Pants |
Shoes > Women's Shoes > Running Shoes | Accessories > Sunglasses |
Clothing > Men's Clothing > T-Shirts. Product: {product}
```

- Running shoes -> `Shoes > Women's Shoes > Running Shoes`
- Sunglasses -> `Accessories > Sunglasses`

## Search tags

```text
Generate exactly 5 lowercase search tags using only these facts: {facts}.
Return only a valid JSON array. Do not add unsupported attributes.
```

Cases: T-shirt and sunglasses.

## Customer support

```text
Answer using only supplied facts. If unknown, say the product information does
not specify it. Return only the answer. Facts: {facts}. Question: {question}
```

- Shirt material -> expected: linen blend.
- Sunglasses UV400 -> expected: unknown; no UV claim.

## Strict product-attribute JSON

```text
Return only valid JSON with exactly these keys: {keys}. Use only supplied facts
and null for unknown values. Add no text or extra keys.
```

- T-shirt: `product_type, audience, color, material, fit, brand, size`.
- Sunglasses: `product_type, audience, frame_color, frame_shape, lens_color, frame_material, polarization, uv_rating, brand`.

Pass only when JSON parses, keys match exactly, unknowns are `null`, and no
value is invented.
