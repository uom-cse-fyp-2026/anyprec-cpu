from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from anyprec import model as storage
from anyprec.__main__ import cpu_features
from anyprec.config import ROOT, Model, load

WEIGHTS = b"test-only weight payload"


@pytest.fixture
def model(tmp_path: Path) -> Model:
    return Model(
        repo_id="example/fixture",
        revision="a" * 40,
        files=("config.json",),
        weights={"model.safetensors": hashlib.sha256(WEIGHTS).hexdigest()},
        cache=tmp_path / "cache",
        artifacts=tmp_path / "artifacts",
        prompt="Hello",
        seed=42,
    )


def materialize(model: Model, name: str, content: bytes) -> Path:
    # Use the actual Hub lookup on a disposable snapshot with no network.
    directory = model.cache / "models--example--fixture" / "snapshots" / model.revision
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(content)
    return path


def test_configuration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ANYPREC_MODEL_DIR", str(tmp_path / "hub"))
    monkeypatch.setenv("ANYPREC_ARTIFACT_DIR", str(tmp_path / "experiments"))
    monkeypatch.setenv("ANYPREC_SEED", "17")
    configured = load(ROOT / "config/model.toml")
    assert configured.repo_id == "Qwen/Qwen3-0.6B-Base"
    assert configured.cache == tmp_path / "hub"
    assert configured.artifacts == tmp_path / "experiments"
    assert configured.seed == 17


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "main"),
        ("tokenizer.json", "../tokenizer.json"),
        ("model.safetensors", "pytorch_model.bin"),
    ],
)
def test_invalid_config(tmp_path: Path, old: str, new: str) -> None:
    template = (ROOT / "config/model.toml").read_text()
    path = tmp_path / "model.toml"
    path.write_text(template.replace(old, new))
    with pytest.raises(ValueError):
        load(path)


def test_missing_shard(model: Model) -> None:
    model = replace(model, weights={**model.weights, "second.safetensors": "0" * 64})
    materialize(model, "config.json", b"{}")
    materialize(model, "model.safetensors", WEIGHTS)
    with pytest.raises(FileNotFoundError, match="second.safetensors"):
        storage.snapshot(model)


@pytest.mark.parametrize("damaged", [False, True])
def test_download_repairs_only_missing_or_damaged_file(
    model: Model, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    config = materialize(model, "config.json", b"{}")
    if damaged:
        materialize(model, "model.safetensors", b"corrupt")

    def fetch(*, filename: str, **kwargs: object) -> str:
        assert kwargs["revision"] == model.revision
        assert kwargs["force_download"] is damaged
        return str(materialize(model, filename, WEIGHTS))

    remote = Mock(side_effect=fetch)
    monkeypatch.setattr(storage, "hf_hub_download", remote)
    assert storage.download(model) == config.parent
    assert storage.download(model) == config.parent
    remote.assert_called_once()
    assert remote.call_args.kwargs["filename"] == "model.safetensors"


def test_rejects_bad_download(model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    materialize(model, "config.json", b"{}")
    weight = materialize(model, "model.safetensors", b"bad")
    monkeypatch.setattr(storage, "hf_hub_download", Mock(return_value=str(weight)))
    with pytest.raises(ValueError, match="model.safetensors"):
        storage.download(model)


def test_repairs_empty_weight(model: Model, monkeypatch: pytest.MonkeyPatch) -> None:
    materialize(model, "config.json", b"{}")
    materialize(model, "model.safetensors", b"")
    assert storage.missing_files(model) == ["model.safetensors"]

    def fetch(*, filename: str, force_download: bool, **kwargs: object) -> str:
        assert force_download
        return str(materialize(model, filename, WEIGHTS))

    monkeypatch.setattr(storage, "hf_hub_download", fetch)
    storage.download(model)
    assert storage.missing_files(model) == []


def test_cpu_features_report_common_flags(tmp_path: Path) -> None:
    path = tmp_path / "cpuinfo"
    assert cpu_features(path) == []
    path.write_text("flags : avx sse avx2\nflags : sse avx\n")
    assert cpu_features(path) == ["avx", "sse"]
    path.write_text("Features : asimd aes\n")
    assert cpu_features(path) == ["aes", "asimd"]
