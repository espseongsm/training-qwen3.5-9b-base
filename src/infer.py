from __future__ import annotations

from pathlib import Path

import torch

from src.callcenter import strip_hidden_reasoning


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


@torch.inference_mode()
def save_sample_response(
    model,
    tokenizer,
    prompt: str,
    output_path: Path,
    max_new_tokens: int,
    system_prompt: str | None = None,
) -> None:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    device = _model_device(model)
    model_inputs = {key: value.to(device) for key, value in model_inputs.items()}

    generated = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    completion = generated[0][model_inputs["input_ids"].shape[-1] :]
    response_text = strip_hidden_reasoning(
        tokenizer.decode(completion, skip_special_tokens=True)
    )

    output_path.write_text(
        f"System:\n{system_prompt or ''}\n\nPrompt:\n{prompt}\n\nResponse:\n{response_text}\n",
        encoding="utf-8",
    )
