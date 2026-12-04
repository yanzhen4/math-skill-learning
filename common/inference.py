"""Generate batched text completions for transfer evaluations."""

from collections.abc import Sequence
from typing import Any

import torch


@torch.inference_mode()
def generate_completions(
    model: Any,
    tokenizer: Any,
    messages: Sequence[list[dict[str, str]]],
    template_kwargs: dict[str, Any],
    max_new_tokens: int,
    **generate_kwargs: Any,
) -> list[dict[str, Any]]:
    """Return each completion's text, token count, and whether it hit the token limit.

    With num_return_sequences=k, each prompt's k completions are consecutive.
    """
    prompts = [
        tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, **template_kwargs
        )
        for chat in messages
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
    inputs = inputs.to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        **generate_kwargs,
    )

    completions = []
    for ids in output_ids[:, inputs["input_ids"].shape[1] :]:
        eos_positions = (ids == tokenizer.eos_token_id).nonzero()
        truncated = len(eos_positions) == 0
        length = len(ids) if truncated else int(eos_positions[0])
        completions.append(
            {
                "completion": tokenizer.decode(ids[:length], skip_special_tokens=True),
                "completion_tokens": length,
                "truncated": truncated,
            }
        )
    return completions
