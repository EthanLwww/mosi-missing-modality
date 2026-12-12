import numpy as np
import pytest
import torch

from mosi_mvp.av_expert import AVExpert, make_av_inputs


def test_independent_frame_support_and_area_resampling():
    a = np.array([0, 1, 0, 3, 8, 0, 0], dtype=float)[None, :, None]
    v = np.array([0, 0, 7, 0, 0, 0, 0], dtype=float)[None, :, None]
    x, y = make_av_inputs(a, v)
    assert x.shape == y.shape == (1, 17, 1)
    assert x.dtype == y.dtype == np.float32
    np.testing.assert_allclose(x[0, :5, 0], [4, np.std([1, 3, 8]), 1, 8, 3.5])
    np.testing.assert_allclose(x[0, 5:, 0], np.repeat([1, 3, 8], 4))
    np.testing.assert_allclose(y[0, :, 0], [7, 0, 7, 7, 0] + [7] * 12)
    with_bounds = make_av_inputs(a, v, np.array([6]))
    np.testing.assert_array_equal(x, with_bounds[0])
    np.testing.assert_array_equal(y, with_bounds[1])
    np.testing.assert_array_equal(make_av_inputs(a, np.zeros_like(v))[0], x)
    np.testing.assert_array_equal(make_av_inputs(np.zeros_like(a), v)[1], y)


def test_nonfinite_gaps_empty_clips_and_alignment_boundaries():
    a = np.array([[11, np.inf, 1, 99, 22], [0, np.nan, -np.inf, 0, 0]])[:, :, None]
    v = np.zeros_like(a)
    x, y = make_av_inputs(a, v, np.array([4, 5]))
    np.testing.assert_allclose(x[0, :, 0], [1, 0, 1, 1, 0] + [1] * 12)
    assert not np.any(x[1]) and not np.any(y)
    for invalid in ([3], [-1, 1], [3.5, 4], [6, 4], [np.nan, 4]):
        with pytest.raises(ValueError):
            make_av_inputs(a, v, np.array(invalid))
    with pytest.raises(ValueError):
        make_av_inputs(a, v[:, :-1])


def test_reversal_changes_time_order_and_preserves_statistics():
    s = np.arange(1, 42, dtype=float)[None, :, None]
    x, y = make_av_inputs(s, s[:, ::-1])
    np.testing.assert_allclose(x[:, :5], y[:, :5])
    np.testing.assert_allclose(x[:, 5:], y[:, 5:][:, ::-1])
    np.testing.assert_allclose(x[:, 5:].mean(1), s.mean(1))


@pytest.mark.parametrize("variant", ["temporal", "stats"])
def test_mask_isolation_scores_and_gradients(variant):
    model = AVExpert((17, 5), (17, 20), variant).eval()
    a = torch.randn(4, 17, 5, requires_grad=True)
    v = torch.randn(4, 17, 20, requires_grad=True)
    mask = torch.tensor([[1, 1], [0, 1], [1, 0], [0, 0]], dtype=torch.bool)
    pred = model(a, v, mask)
    assert pred.shape == (4,) and pred.abs().max() <= 3 and pred[-1] == 0
    a_bad = a.masked_fill(~mask[:, 0, None, None], float("nan"))
    v_bad = v.masked_fill(~mask[:, 1, None, None], float("inf"))
    torch.testing.assert_close(pred, model(a_bad, v_bad, mask))
    pred.sum().backward()
    for index, x in enumerate((a, v)):
        assert torch.isfinite(x.grad).all()
        assert not x.grad[~mask[:, index]].any()
        assert x.grad[mask[:, index]].abs().sum() > 0
    assert model(a[:1], v[:1], mask[:1]).shape == (1,)
    with pytest.raises(ValueError):
        model(a, v, torch.ones(4, 3))


def test_statistics_only_ignores_ordered_frames():
    model = AVExpert((17, 5), (17, 20), "stats").eval()
    a, v = torch.randn(2, 17, 5), torch.randn(2, 17, 20)
    mask = torch.ones(2, 2)
    pred = model(a, v, mask)
    a[:, 5:] = v[:, 5:] = 0
    torch.testing.assert_close(pred, model(a, v, mask))
