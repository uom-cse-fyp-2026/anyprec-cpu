from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed


def run(directory: Path, prompt: str, seed: int) -> dict[str, int | str]:
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise RuntimeError("A CPU-only PyTorch build is required. Run just build.")
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    if any(t.device.type != "cpu" for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Model contains a non-CPU tensor")
    encoded = tokenizer(prompt, return_tensors="pt")
    ids = encoded["input_ids"]
    attention = encoded["attention_mask"]
    if ids.shape[1] == 0:
        raise ValueError("The smoke prompt produced zero tokens")
    # Use a fresh greedy config so checkpoint sampling and postprocessors do not
    # change the token that should agree with the raw next-token logits.
    generation = GenerationConfig(
        max_new_tokens=1,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=attention, use_cache=False).logits
        if logits.shape != (*ids.shape, model.config.vocab_size):
            raise RuntimeError(f"Unexpected logits shape {tuple(logits.shape)}")
        if logits.device.type != "cpu" or not torch.isfinite(logits).all().item():
            raise RuntimeError("Expected finite CPU logits")
        expected = logits[0, -1].argmax().item()
        sequence = model.generate(
            input_ids=ids,
            attention_mask=attention,
            generation_config=generation,
            use_model_defaults=False,
        )
    if sequence.shape != (1, ids.shape[1] + 1) or not torch.equal(sequence[:, :-1], ids):
        raise RuntimeError("Generation did not append exactly one token to the prompt")
    actual = sequence[0, -1].item()
    if actual != expected:
        raise RuntimeError(f"Generated token {actual} differs from forward argmax {expected}")
    return {
        "device": str(logits.device),
        "dtype": str(logits.dtype),
        "input_tokens": ids.shape[1],
        "next_token_id": actual,
        "next_token": tokenizer.decode([actual]),
    }
