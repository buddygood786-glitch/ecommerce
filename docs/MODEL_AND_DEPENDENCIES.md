> Historical document. For the implementation as of 2026-09-10, see [CURRENT_STATUS.md](CURRENT_STATUS.md) and the [root README](../README.md). Model deployment claims below must not be assumed to describe this checkout.

# Model and dependency setup

## LLM used

PromoterX uses **Qwen3-VL-2B-Instruct** as its base model.

- Training model: Hugging Face format in `models/qwen3-vl-2b-hf/`
- Base inference model: `Qwen3VL-2B-Instruct-Q4_K_M.gguf`
- Vision projector: `mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf`
- Product-copywriting method: supervised LoRA
- Selected product-copywriting checkpoint: `checkpoint-450`
- Demo model: merged, Q4_K_M-quantized product-copywriting model

Model weights are excluded from Git because they are large. Download or copy them into `models/` locally.

## Required software

- Python 3.11
- Node.js 20 or newer
- MongoDB Community Server
- NVIDIA CUDA-compatible environment for LoRA training
- llama.cpp for GGUF inference

## Python setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the PyTorch build matching the computer's CUDA version first.

## Backend setup

```powershell
cd apps/backend
npm install
Copy-Item .env.example .env
```

## Frontend setup

```powershell
cd apps/frontend
npm install
Copy-Item .env.example .env
```

The committed `package-lock.json` files preserve the Node dependency versions.

## Dataset roles

- `data/product_copywriting/train.jsonl`: 900 training records
- `data/product_copywriting/validation.jsonl`: 90 checkpoint-selection records
- `data/product_copywriting/test.jsonl`: 180 before/after evaluation records

## Main commands

```powershell
python scripts/train_product_copywriting_lora.py --epochs 3
python scripts/evaluate_product_copywriting_lora.py --help
python scripts/merge_product_copywriting_lora.py
.\scripts\start_demo.ps1
```

