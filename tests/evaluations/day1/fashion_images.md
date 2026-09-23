# Day 1 fashion product-image evaluation

Run each case with the local Qwen3-VL test runner and record the raw response,
end-to-end latency, product identification, visible-text extraction, colors,
material claims, category, JSON validity, and unsupported attributes.

## Prompt

```text
Analyze only what is visible in this product image. Return valid JSON with
exactly these keys: product_type, visible_text, primary_color,
secondary_colors, material, category, attributes. Use null when unknown. Do
not invent details.
```

## Cases

- `tests/images/1163.jpg`: blue sports jersey with prominent front text.
- `tests/images/1165.jpg`: woman wearing a black blazer; no visible text.
- `tests/images/1525.jpg`: black Puma backpack with a large graphic and text.
- `tests/images/1533.jpg`: red Puma T-shirt with a white chest logo.
- `tests/images/1536.jpg`: plain dark-gray T-shirt; no visible text.
- `tests/images/1579.jpg`: woman wearing a black sleeveless top and gray pants.
- `tests/images/1594.jpg`: light gray/white lace-up shoe with unclear tiny detail.

All source images are only 60 by 80 pixels, making OCR and fine attribute
recognition deliberately difficult.
