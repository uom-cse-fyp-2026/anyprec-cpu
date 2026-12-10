import numpy as np
import pytest

from anyprec.quantizers import Parent, nested, symmetric


def test_prototype_w4_bytes_and_scales() -> None:
    # The two-row group/tail example from Prototype 00's weight_scales_and_tails.
    w = np.array([[7, -7, 0, 14, -14], [0, 0, 0, 0, 0]], dtype=np.float32)
    rep = symmetric(w, 4, 3)
    np.testing.assert_array_equal(rep.scales, [[1, 2], [1, 1]])
    assert rep.payload.tobytes() == bytes([0x97, 0x70, 0x09, 0, 0, 0])
    np.testing.assert_array_equal(rep.dense(), w)


@pytest.mark.parametrize("bits", range(3, 9))
def test_signed_round_trip_and_ties(bits: int) -> None:
    limit = (1 << (bits - 1)) - 1
    w = np.array([[limit, -limit, 1.5, -0.5, 0]], dtype=np.float32)
    rep = symmetric(w, bits, 5)
    np.testing.assert_array_equal(rep.dense(), [[limit, -limit, 2, -1, 0]])
    assert rep.payload.nbytes == (5 * bits + 7) // 8


def test_parent_uses_precision_specific_table() -> None:
    tables = tuple(np.arange(2**b, dtype=np.float16)[None, :] + b for b in range(3, 9))
    parent = Parent(np.array([[0, 129, 255]], dtype=np.uint8), tables)
    np.testing.assert_array_equal(parent.dense(3), [[3, 7, 10]])
    np.testing.assert_array_equal(parent.dense(8), [[8, 137, 263]])


def test_pinned_upstream_parent() -> None:
    pytest.importorskip("flash1dkmeans")
    rng = np.random.default_rng(42)
    w = rng.normal(size=(2, 512)).astype(np.float32)
    parent = nested(w, np.ones_like(w), 42)
    assert parent.labels.shape == w.shape
    errors = []
    for bits in range(3, 9):
        assert parent.tables[bits - 3].shape == (2, 2**bits)
        errors.append(np.linalg.norm(w - parent.dense(bits)))
    assert np.isfinite(errors).all()
    assert errors[-1] < errors[0]
