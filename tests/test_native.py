import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from anyprec.benchmark import generate
from anyprec.checkpoint import (
    PRECISIONS,
    Checkpoint,
    PackedMatrix,
    find_parent,
    finish_checkpoint,
    projection_layers,
    sha256,
)
from anyprec.native import AnyPrecisionLinear, set_precision
from anyprec.validation import check_projection, evaluate, read_samples


def fixture_matrix(path: Path, rows: int, width: int) -> PackedMatrix:
    # Independent tiny fixtures also run without the optional Numba packer.
    rng = np.random.default_rng(42)
    words = rng.integers(-(2**31), 2**31, (8, rows, width // 32), dtype=np.int32)
    tensors = {"qweight": words}
    for bits in PRECISIONS:
        tensors[f"lut{bits}"] = rng.normal(0, 0.02, (rows, 2**bits)).astype(np.float16)
    save_file(tensors, str(path))
    return PackedMatrix(path, rows, width)


@pytest.mark.parametrize("width", [32, 160, 1024, 1056, 2048])
def test_projection(tmp_path: Path, width: int) -> None:
    matrix = fixture_matrix(tmp_path / "test.safetensors", 5, width)
    torch.manual_seed(7)
    x = torch.randn(2, 7, width * 2)[..., ::2]
    for bits in PRECISIONS:
        dense = torch.from_numpy(matrix.dense(bits))
        for sequential in (False, True):
            op = matrix.linear(bits, sequential=sequential)
            assert op._active.codes.nbytes == bits * width * 5 // 8
            assert op._active.lut.shape == (5, 1 << bits)
            for inputs in (x, x[0, 0], x[:1, :1], x[:0]):
                result = op(inputs)
                torch.testing.assert_close(result, inputs @ dense.T, rtol=2e-5, atol=1e-5)


def test_concurrent_and_invalid_inputs(tmp_path: Path) -> None:
    matrix = fixture_matrix(tmp_path / "test.safetensors", 5, 160)
    op = matrix.linear(4)
    x = torch.ones(9, 160)
    expected = x @ torch.from_numpy(matrix.dense(4)).T
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(op, [x] * 6):
            torch.testing.assert_close(result, expected)
    for invalid in (torch.tensor(1.0), x.double(), x[:, :-1], x.to("meta")):
        with pytest.raises(ValueError):
            op(invalid)
    with pytest.raises(RuntimeError, match="inference-only"):
        op(x.requires_grad_())
    for bits in (2, 9, 4.0):
        with pytest.raises(ValueError, match="precision"):
            matrix.linear(bits)


@pytest.fixture
def parent(tmp_path: Path) -> Checkpoint:
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=4,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"x": 2, "y": 3, "<unk>": 1, "<pad>": 0})),
        unk_token="<unk>",
        pad_token="<pad>",
    )
    staging = tmp_path / "staging"
    staging.mkdir()
    for key, layer in projection_layers(model).items():
        fixture_matrix(staging / f"{key}.safetensors", *layer.weight.shape)
    samples = tmp_path / "samples.json"
    samples.write_text(json.dumps({"test": [[2, 3, 1], [1, 2, 3]]}))
    provenance = {"samples_sha256": sha256(samples)}
    return finish_checkpoint(
        staging, tmp_path / "parent", model, tokenizer, tmp_path, provenance
    )


@torch.inference_mode()
def test_model_and_switching(parent: Checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = torch.tensor([[2, 3, 1, 2]])
    with monkeypatch.context() as patch:
        patch.setattr(PackedMatrix, "dense", lambda *args: pytest.fail("dense projection"))
        model = parent.load_model(3, backend="scalar")
        assert model.lm_head.weight is model.model.embed_tokens.weight
        layers = projection_layers(model)
        assert len(layers) == 14
        assert all(isinstance(op, AnyPrecisionLinear) for op in layers.values())
        assert all(not hasattr(op, "weight") for op in layers.values())
        generated = model.generate(ids, max_new_tokens=2, do_sample=False, eos_token_id=None)
        assert generated.shape == (1, 6)
    for bits in PRECISIONS:
        set_precision(model, bits)
        dense = parent.load_model(bits)
        reference = dense(ids).logits
        torch.testing.assert_close(model(ids).logits, reference, rtol=1e-4, atol=1e-5)
        control = parent.load_model(bits, backend="sequential")
        torch.testing.assert_close(control(ids).logits, reference, rtol=1e-4, atol=1e-5)
    set_precision(model, 4, layer=0)
    set_precision(model, 5, projection="self_attn.q_proj", layer=1)
    assert layers["0.self_attn.q_proj"].bits == 4
    assert layers["1.self_attn.q_proj"].bits == 5
    assert layers["1.self_attn.k_proj"].bits == 8
    with pytest.raises(ValueError, match="No matching"):
        set_precision(model, 5, layer=2)
    with pytest.raises(ValueError, match="precision"):
        set_precision(model, 9)


@torch.inference_mode()
def test_switch_keeps_previous_kv(parent: Checkpoint) -> None:
    ids = torch.tensor([[2, 3, 1]])
    model = parent.load_model(3, backend="scalar")
    cache = model(ids[:, :2], use_cache=True).past_key_values
    previous = cache.layers[0].keys.clone()
    set_precision(model, 8)
    assert cache.get_seq_length() == 2
    actual = model(ids[:, 2:], past_key_values=cache, use_cache=True)
    assert actual.past_key_values is cache
    assert cache.get_seq_length() == 3
    assert torch.equal(cache.layers[0].keys[:, :, :2], previous)
    old = parent.load_model(3)(ids[:, :2], use_cache=True).past_key_values
    oracle = parent.load_model(8)(ids[:, 2:], past_key_values=old, use_cache=True)
    torch.testing.assert_close(actual.logits, oracle.logits, rtol=1e-4, atol=1e-5)


def test_find_valid_parent(parent: Checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    root = parent.directory.parent
    monkeypatch.delenv("ANYPREC_PARENT", raising=False)
    monkeypatch.setenv("ANYPREC_ARTIFACT_DIR", str(root))
    target = root / "runs/valid/parent"
    target.parent.mkdir(parents=True)
    parent.directory.rename(target)
    broken = root / "runs/bad/parent"
    broken.mkdir(parents=True)
    (broken / "parent.json").write_text("{}")
    assert find_parent().directory == target
    with pytest.raises(KeyError):
        find_parent(broken)


def test_native_metrics(parent: Checkpoint, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANYPREC_SAMPLES", raising=False)
    windows = read_samples(parent)
    assert len(check_projection(parent)) == 24
    result = evaluate(parent, 4, windows, None)
    assert result["targets"] == 4
    assert result["passed"]
    assert result["scalar_vs_fp32"] is None
    trial = generate(parent.load_model(4, backend="scalar"), windows[0], 3)
    assert len(trial["generated_ids"]) == 4
    assert len(trial["decode_ms"]) == 3
    (parent.directory.parent / "samples.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        read_samples(parent)


def test_invalid_projection_geometry(tmp_path: Path) -> None:
    path = tmp_path / "projection.safetensors"
    matrix = fixture_matrix(path, 5, 32)
    with pytest.raises(ValueError, match="shape"):
        PackedMatrix(matrix.path, 5, 64).linear(3)
    with pytest.raises(ValueError, match="divisible"):
        PackedMatrix(matrix.path, 5, 33).linear(3)
