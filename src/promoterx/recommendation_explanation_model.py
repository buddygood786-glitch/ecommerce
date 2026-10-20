"""Local Qwen3-VL 4-bit inference for Adapter 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Qwen3VLForConditionalGeneration,
)

from .recommendation_explanation import (
    SYSTEM_PROMPT,
    RecommendationDatasetError,
    model_input,
    validate_explanation,
    validate_match_evidence,
)


def load_model(
    model_dir: str | Path, adapter_dir: str | Path | None = None
) -> tuple[Any, Any]:
    base_path = Path(model_dir).resolve()
    if not base_path.is_dir():
        raise FileNotFoundError(
            f"Local Qwen3-VL checkpoint not found: {base_path}; model downloads are not automatic"
        )
    if adapter_dir is not None and not Path(adapter_dir).is_dir():
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; 4-bit Adapter 4 inference requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The available GPU does not support the required BF16 compute")

    tokenizer = AutoTokenizer.from_pretrained(
        str(base_path), local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer has neither a pad token nor an EOS token")
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(base_path),
        quantization_config=quantization,
        device_map={"": 0},
        local_files_only=True,
        trust_remote_code=False,
    )
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(
            model,
            str(Path(adapter_dir).resolve()),
            local_files_only=True,
            is_trainable=False,
        )
    model.eval()
    return model, tokenizer


def generate_explanation(
    model: Any,
    tokenizer: Any,
    product: dict[str, Any],
    matches: list[dict[str, Any]],
    *,
    max_new_tokens: int = 64,
    validate_output: bool = True,
) -> str:
    verified = validate_match_evidence(product, matches)
    record = {"product": product, "matches": verified}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": model_input(record)},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = generated[0][inputs["input_ids"].shape[1] :]
    output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if validate_output:
        unsupported = validate_explanation(output, product, verified)
        if unsupported:
            raise RecommendationDatasetError(
                "Generated explanation failed grounding validation: "
                + ", ".join(unsupported)
            )
    return output
