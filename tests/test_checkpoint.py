from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from anyprec.checkpoint import (
    PRECISIONS,
    Checkpoint,
    finish_checkpoint,
    projection_layers,
    write_matrix,
)
from anyprec.quantizers import Parent, upstream_module


def fixture_parent(rows: int, width: int) -> Parent:
    rng = np.random.default_rng(width + rows)
    labels = rng.integers(0, 256, (rows, width), dtype=np.uint8)
    tables = tuple(
        rng.normal(0, 0.02, size=(rows, 2**b)).astype(np.float16) for b in PRECISIONS
    )
    return Parent(labels, tables)


@pytest.mark.parametrize("width", [32, 160, 1024, 1056, 2048])
def test_upstream_packing_oracle(tmp_path: Path, width: int) -> None:
    pytest.importorskip("numba")
    parent = fixture_parent(3, width)
    saved = write_matrix(tmp_path / "projection.safetensors", parent)
    # Feed the same unmodified labels and LUTs to the authors' file-based packer.
    (tmp_path / "weights").mkdir()
    torch.save({"k": parent.labels[:, None, :]}, tmp_path / "weights/l0.pt")
    for bits, table in zip(PRECISIONS, parent.tables, strict=True):
        directory = tmp_path / f"lut_{bits}"
        directory.mkdir()
        torch.save({"k": table[:, None, :]}, directory / "l0.pt")
    _, oracle = upstream_module("pack")._process_layer_data(
        (0, str(tmp_path), "model", "layers", ["k"], 8, 3)
    )
    stored = load_file(str(saved.path))
    for key, array in stored.items():
        np.testing.assert_array_equal(array, oracle[f"model.layers.0.k.{key}"])
    for bits in PRECISIONS:
        np.testing.assert_array_equal(saved.dense(bits), parent.dense(bits))
    with pytest.raises(ValueError, match="precision"):
        saved.dense(2)


def test_standalone_parent_logits(tmp_path: Path) -> None:
    pytest.importorskip("numba")
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=4,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    original = Qwen3ForCausalLM(cfg).eval()
    vocab = {"<pad>": 0, "<unk>": 1, "x": 2, "y": 3}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        pad_token="<pad>",
        unk_token="<unk>",
    )
    staging = tmp_path / "parent.incomplete"
    complete = tmp_path / "parent"
    staging.mkdir()
    layers = projection_layers(original)
    fitted = {}
    for key, layer in layers.items():
        fitted[key] = fixture_parent(*layer.weight.shape)
        write_matrix(staging / f"{key}.safetensors", fitted[key])
    with pytest.raises(ValueError, match="No completed"):
        Checkpoint.open(staging)
    finish_checkpoint(staging, complete, original, tokenizer, tmp_path, {"seed": 42})
    assert not staging.exists()
    checkpoint = Checkpoint.open(complete)
    assert checkpoint.aliases["lm_head.weight"] == "model.embed_tokens.weight"
    ids = torch.tensor([[2, 3]])
    with torch.no_grad():
        for bits in PRECISIONS:
            for key, layer in layers.items():
                layer.weight.copy_(torch.from_numpy(fitted[key].dense(bits)))
            restored = checkpoint.load_model(bits)
            assert restored.lm_head.weight is restored.model.embed_tokens.weight
            actual = restored(ids).logits
            torch.testing.assert_close(actual, original(ids).logits, rtol=0, atol=0)
    with (complete / "remaining.safetensors").open("ab") as stream:
        stream.write(b"damaged")
    with pytest.raises(ValueError, match="Invalid checkpoint member"):
        Checkpoint.open(complete)
