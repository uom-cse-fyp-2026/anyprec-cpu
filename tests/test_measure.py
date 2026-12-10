import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from anyprec.measure import quality, timing


def test_paired_metrics_and_cached_decode() -> None:
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
        )
    ).eval()
    windows = [torch.arange(16)[None, :], torch.arange(16, 32)[None, :]]
    base, reference = quality(model, windows, None)
    paired, _ = quality(model, windows, reference)
    assert base["perplexity"] == pytest.approx(paired["perplexity"])
    assert paired["delta_perplexity"] == pytest.approx(0)
    assert paired["agreement"] == 1
    assert paired["last_token_kl"] == pytest.approx(0)
    times = timing(model, windows, repeats=2)
    assert times["prefill_tokens"] == 8
    assert times["decode_tokens"] == 8
    assert len(times["observations_ms"]) == 4
    assert times["prefill_ms_p50"] > 0
    assert times["decode_ms_per_token_p50"] > 0
