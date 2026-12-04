"""Load a text-only model and tokenizer for legacy experiments."""

from typing import Any

from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(model_config: dict[str, str]) -> tuple[Any, Any]:
    """Load the text-only model and its tokenizer at the pinned revision."""
    name, revision = model_config["name"], model_config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=model_config["dtype"]
    )
    return model, tokenizer
