"""Unit tests for the shared library."""
import numpy as np
import pytest

from edgelab import cost, data, features as F, nn, quant


def test_symmetric_error_bounded_by_half_step():
    w = np.random.default_rng(0).normal(size=1000)
    s = quant.symmetric_scale(w)
    back = quant.dequantize(quant.quantize(w, s), s)
    assert np.abs(w - back).max() <= s / 2 + 1e-12


def test_asymmetric_zero_is_exact():
    s, z = quant.asymmetric_params(0.0, 6.0)
    assert z == -128
    assert quant.dequantize(quant.quantize(np.array([0.0]), s, z), s, z)[0] == 0.0


@pytest.mark.parametrize("M", [0.9, 0.5, 0.123456, 1e-3, 3.7e-6])
def test_fixed_point_multiplier_matches_float(M):
    m0, rs = quant.quantize_multiplier(M)
    acc = np.array([-1_000_000, -12345, -1, 0, 1, 777, 2_000_000])
    got = quant.apply_multiplier(acc, m0, rs)
    assert np.all(np.abs(got - np.round(acc * M)) <= 1)


def test_integer_model_agrees_with_float():
    Xtr, ytr, _, _, Xte, yte = data.load_digits_split()
    m = nn.MLP([64, 32, 10])
    nn.train(m, Xtr, ytr, epochs=5)
    q = quant.QuantizedMLP.from_float(m, Xtr[:100])
    assert np.mean(q.predict(Xte) == m.predict(Xte)) > 0.97


def test_training_learns():
    Xtr, ytr, _, _, Xte, yte = data.load_digits_split()
    m = nn.MLP([64, 32, 10])
    nn.train(m, Xtr, ytr, epochs=10)
    assert m.accuracy(Xte, yte) > 0.9


def test_mfcc_shape_is_637():
    clip = data.make_word("ring", 0, np.random.default_rng(0))
    assert F.mfcc(clip).shape == (49, 13)


def test_cost_formulas():
    c = cost.conv2d(24, 24, 16, 48, k=3, bias=False)
    assert c["weights"] == 6912 and c["macs"] == 6912 * 576
    assert cost.dense(637, 64)["macs"] == 40768


def test_masks_keep_pruned_weights_at_zero():
    Xtr, ytr, *_ = data.load_digits_split()
    m = nn.MLP([64, 16, 10])
    m.masks = [np.zeros_like(w) for w in m.W]
    m.masks[1][:] = 1
    nn.train(m, Xtr, ytr, epochs=1)
    assert np.count_nonzero(m.W[0]) == 0
