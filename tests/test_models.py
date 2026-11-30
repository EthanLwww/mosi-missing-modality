"""Behavioral checks for missing-modality handling, independent of training data."""

import pytest
import torch

from mosi_mvp.models import MODALITIES, build_model


DIMS = {"text": 8, "audio": 3, "vision": 5}
NAMES = ["text", "audio", "vision", "concat", "gated"]


def features(batch_size=4):
    return {name: torch.randn(batch_size, size) for name, size in DIMS.items()}


@pytest.mark.parametrize("name", NAMES)
def test_unavailable_features_cannot_change_predictions(name):
    torch.manual_seed(12)
    model = build_model(name, DIMS, hidden_dim=12).eval()
    original = features()
    mask = torch.tensor([[0, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]])
    changed = {key: value.clone() for key, value in original.items()}
    for index, modality in enumerate(MODALITIES):
        changed[modality][mask[:, index] == 0] = float("nan")
    with torch.no_grad():
        expected = model(original, mask)
        actual = model(changed, mask)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_all_missing_has_learnable_prior_and_finite_gradient(name):
    model = build_model(name, DIMS, hidden_dim=12, dropout=0)
    mask = torch.zeros(4, 3)
    prediction = model(features(), mask)
    torch.testing.assert_close(prediction, torch.zeros(4))
    loss = (prediction - 1.0).square().mean()
    loss.backward()
    assert model.prior.grad is not None
    assert torch.isfinite(model.prior.grad)
    assert model.prior.grad.abs() > 0


def test_gates_only_weight_present_modalities():
    model = build_model("gated", DIMS, hidden_dim=12).eval()
    mask = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 0], [0, 0, 0]])
    with torch.no_grad():
        weights = model.attention_weights(features(), mask)
    assert (weights[mask == 0] == 0).all()
    torch.testing.assert_close(weights.sum(1), torch.tensor([1.0, 1.0, 1.0, 0.0]))
    assert weights[2, 1] == 1.0


@pytest.mark.parametrize("name", NAMES)
def test_outputs_respect_annotation_range(name):
    model = build_model(name, DIMS, hidden_dim=12).eval()
    large = {key: value * 1e6 for key, value in features().items()}
    with torch.no_grad():
        output = model(large, torch.ones(4, 3))
    assert output.shape == (4,)
    assert torch.isfinite(output).all()
    assert (output >= -3).all() and (output <= 3).all()


@pytest.mark.parametrize("name", MODALITIES)
def test_unimodal_model_ignores_other_modalities(name):
    model = build_model(name, DIMS, hidden_dim=12).eval()
    batch = features()
    changed = {key: value if key == name else value + 1000 for key, value in batch.items()}
    with torch.no_grad():
        torch.testing.assert_close(model(batch, torch.ones(4, 3)), model(changed, torch.ones(4, 3)))


def test_bad_mask_shape_fails_clearly():
    with pytest.raises(ValueError, match="mask must have shape"):
        build_model("gated", DIMS)(features(), torch.ones(4, 2))


@pytest.mark.parametrize("name", NAMES)
def test_prior_initialization_uses_sentiment_scale(name):
    model = build_model(name, DIMS, hidden_dim=12).eval()
    model.set_prior(-1.25)
    with torch.no_grad():
        prediction = model(features(), torch.zeros(4, 3))
    torch.testing.assert_close(prediction, torch.full((4,), -1.25))


def test_prior_rejects_invalid_label_scale():
    model = build_model("gated", DIMS)
    with pytest.raises(ValueError, match="finite sentiment score"):
        model.set_prior(float("nan"))
    with pytest.raises(ValueError, match="finite sentiment score"):
        model.set_prior(4.0)
