"""Exercise the report with synthetic predictions and a synthetic archive."""

import csv
import json

import numpy as np
import pytest

from mosi_mvp.evaluation import make_conditions
from mosi_mvp.robust_report import write_report


@pytest.fixture
def example(tmp_path):
    y = np.array([-1, 0, 1, -1, 1, 2])
    ids = np.array([f"v{i // 2}$_${i}" for i in range(len(y))])
    old = {
        f"gated__{seed}__{name}": np.zeros_like(y)
        for name in make_conditions(len(y)) for seed in (11, 22, 33)
    }
    np.savez(tmp_path / "test_predictions.npz", id=ids, y=y, **old)
    predictions = {
        model: {name: np.zeros((3, len(y))) for name in make_conditions(len(y))}
        for model in ("fusion", "text_only", "av_only")
    }
    fusion = predictions["fusion"]
    fusion["audio_only"] = fusion["vision_only"] = fusion["missing_text"]
    fusion["text_only"] = fusion["complete"] = predictions["text_only"]["complete"] = np.tile(y, (3, 1))
    config = dict(av="temporal", text="example", alpha=0, device="cpu", unrelated="hidden")
    return dict(output=tmp_path / "report", y=y, ids=ids, predictions=predictions,
                selection=config, root=tmp_path)


def test_text_improvements_do_not_imply_fusion_gain(example):
    result = write_report(**example)
    output = example["output"]
    assert result == json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert result["meets_target"] and result["n_nonzero"] == 5
    assert result["models"]["fusion"]["complete"]["acc2"] == 1
    assert result["models"]["gated"]["complete"]["corr"] is None
    assert result["models"]["gated"]["complete"]["corr_runs"] == 0
    assert "unrelated" not in result["selection"]
    with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (4 * 8 + 3) * 3
    assert [int(r["seed"]) for r in rows[:3]] == [11, 22, 33]
    pairs = json.loads((output / "paired.json").read_text(encoding="utf-8"))
    assert pairs["fusion_vs_gated"]["complete"]["acc2_delta"] == pytest.approx(0.6)
    assert pairs["fusion_vs_text_only"]["complete"]["acc2_ci95"] == [0, 0]
    assert pairs["fusion_without_text"]["acc2_delta"] == pytest.approx(-0.6)
    report = (output / "ROBUST_REPORT.md").read_text(encoding="utf-8")
    assert "达到 85% 目标" in report and "不能归功于音画融合" in report
    assert "95% 置信区间" in report and "3 个视频" in report
    assert "hidden" not in report


def test_target_uses_mean_across_runs_not_best_run_or_ensemble(example):
    example["predictions"]["fusion"]["complete"] = np.array(
        [example["y"], example["y"], -example["y"]]
    )
    example["selection"].update(device="cuda", alpha=0.2)
    result = write_report(**example)
    assert not result["meets_target"]
    scores = result["models"]["fusion"]["complete"]
    assert scores["acc2"] == pytest.approx(2 / 3)
    assert scores["acc2_std"] == pytest.approx(np.std([1, 1, 0], ddof=1))
    text = (example["output"] / "ROBUST_REPORT.md").read_text(encoding="utf-8")
    assert "距 85% 还差 18.33 个百分点" in text and "GPU" in text


@pytest.mark.parametrize("problem", ["ids", "y", "missing", "shape", "nonfinite"])
def test_incomparable_inputs_fail_before_writing(example, problem):
    fusion = example["predictions"]["fusion"]
    if problem in ("ids", "y"):
        example[problem] = example[problem][::-1]
    elif problem == "missing":
        del fusion["text_only"]
    elif problem == "shape":
        fusion["complete"] = fusion["complete"].T
    else:
        fusion["missing_text"][1, 1] = np.nan
    with pytest.raises(ValueError):
        write_report(**example)
    assert not example["output"].exists()
