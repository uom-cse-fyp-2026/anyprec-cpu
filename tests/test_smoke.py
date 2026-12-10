from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from anyprec.smoke import run


def test_offline_qwen3_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(11)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "Hello": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(tmp_path)
    config = Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    Qwen3ForCausalLM(config).save_pretrained(tmp_path, safe_serialization=True)
    result = run(tmp_path, "Hello", 11)
    assert result["device"] == "cpu"
    assert result["dtype"] == "torch.float32"
    assert result["input_tokens"] == 1
    assert result == run(tmp_path, "Hello", 11)


def test_rejects_cuda_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "test")
    with pytest.raises(RuntimeError, match="CPU-only"):
        run(tmp_path, "Hello", 11)
