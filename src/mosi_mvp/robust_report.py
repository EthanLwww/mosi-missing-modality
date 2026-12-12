"""Report held-out MOSI scores after variant and fusion selection are frozen."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .evaluation import make_conditions
from .robust_metrics import baseline, paired, summarize

SEEDS = (11, 22, 33)
TARGET = 0.85
METRICS = ("acc2", "balanced_acc2", "f1", "mae", "rmse", "corr")
LABELS = {
    "complete": "三路齐全",
    "missing_text": "缺文字",
    "missing_audio": "缺声音",
    "missing_vision": "缺画面",
    "random_0.1": "随机缺 10%",
    "random_0.3": "随机缺 30%",
    "random_0.5": "随机缺 50%",
    "random_0.7": "随机缺 70%",
    "audio_only": "只听声音",
    "vision_only": "只看画面",
    "text_only": "只读文字",
}


def _average(rows):
    out = {}
    for metric in METRICS:
        values = [r[metric] for r in rows if r[metric] is not None]
        out[metric] = float(np.mean(values)) if values else None
        out[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        if metric == "corr":
            out["corr_runs"] = len(values)
    return out


def _pct(value):
    return "—" if value is None else f"{value:.2%}"


def _num(value):
    return "—" if value is None else f"{value:.3f}"


def _delta(pair, metric="acc2"):
    value, interval = pair[metric + "_delta"], pair[metric + "_ci95"]
    if value is None:
        return "—"
    def fmt(x):
        return f"{100 * x:+.2f}" if metric == "acc2" else f"{x:+.3f}"
    if interval is None:
        return f"{fmt(value)}（区间不可估）"
    return f"{fmt(value)} [{fmt(interval[0])}, {fmt(interval[1])}]"


def _interpret(pair):
    interval = pair["acc2_ci95"]
    if interval is None:
        return "可用视频不足，无法估计变化的稳定性。"
    if interval[0] > 0:
        return "区间整体高于零，支持准确率提高。"
    if interval[1] < 0:
        return "区间整体低于零，提示准确率下降。"
    if interval == [0.0, 0.0]:
        return "这批视频上未观察到准确率差异。"
    return "区间包含零，暂时无法确定准确率有稳定变化。"


def _markdown(summary, pairs):
    models = summary["models"]
    fusion, gated, text = (models[key] for key in ("fusion", "gated", "text_only"))
    full = fusion["complete"]["acc2"]
    missing = fusion["missing_text"]
    old_missing = gated["missing_text"]
    versus_old = pairs["fusion_vs_gated"]
    versus_text = pairs["fusion_vs_text_only"]["complete"]
    config = summary["selection"]
    target = "达到 85% 目标" if summary["meets_target"] else f"距 85% 还差 {(TARGET - full) * 100:.2f} 个百分点"
    hardware = "GPU（CUDA）" if config["device"] == "cuda" else "CPU"
    formula = {
        "blend": "把文本和音画分数按比例加权平均。",
        "residual": "以文本分数为起点，加上音画分数乘以系数的修正量。系数 1 表示直接相加。",
        "uncertain": "当文本分数绝对值低于 1 时，再让音画参与修正，文本分数越接近零，音画影响越大。",
    }[config["mode"]]
    lines = [
        "# 项目 6 追加实验：遮住字幕，还能听懂影评吗？",
        "",
        f"**三路齐全时，融合模型的测试集 Acc2 是 {_pct(full)}，{target}。** "
        f"原门控模型为 {_pct(gated['complete']['acc2'])}。这里看三次训练的平均成绩。",
        "",
        f"**遮掉文字后，Acc2 从原模型的 {_pct(old_missing['acc2'])} 变为 {_pct(missing['acc2'])}。** "
        + _interpret(versus_old["missing_text"]),
        "",
        "## 把两种进步分开看",
        "",
        "想象一段影评。一个人读字幕，另一个人听语气、看表情。"
        "让第二个人先独立练习，再试着把两人的判断合起来。"
        "若换了一位更会读字幕的人，整队也可能得高分。要知道声音和画面有没有帮忙，需要两道对照题。",
        "",
        f"1. **遮住字幕，单靠音画能做得更好吗？** 新旧模型的平衡准确率分别为 "
        f"{_pct(missing['balanced_acc2'])} 和 {_pct(old_missing['balanced_acc2'])}，"
        f"加权 F1 分别为 {_pct(missing['f1'])} 和 {_pct(old_missing['f1'])}。"
        f"这批非中性片段里，始终猜较多的一类也能答对 {_pct(summary['majority_fraction'])}。"
        "这一比例只用来说明类别分布。",
        f"2. **保持读字幕的人不变，加上音画有用吗？** 同一文本模型单独答题得 "
        f"{_pct(text['complete']['acc2'])}，融合后得 {_pct(full)}。"
        + _interpret(versus_text),
        "",
    ]
    lines += [
        formula + "只剩一种非文本输入时修正系数减半。只剩文本时直接使用文本分数，"
        "缺文字时使用可见的音画分支，全部缺失时回退到训练集评分中位数。",
        "",
    ]
    if config["av"].startswith("ridge"):
        lines += ["声音和画面分别用岭回归直接求解。视觉模型学习每句话相对于所在训练视频平均情绪的变化，推理时不使用视频编号或其他片段。重复种子不会改变这个分支，三次相同结果不能作为三份独立证据。", ""]
    if config["alpha"] == 0:
        lines.extend(["所选音画融合系数为零，三路齐全时的成绩不能归功于音画融合。", ""])
    if missing["acc2"] > old_missing["acc2"] and missing["balanced_acc2"] <= old_missing["balanced_acc2"]:
        lines.extend(["缺文字时总体准确率提高，但两类平均识别能力未提高，需警惕模型偏向样本更多的一类。", ""])
    lines += [
        "## 文字依赖有多大？",
        "",
        f"用齐全时的 Acc2 减去缺文字时的 Acc2，原门控模型下降 "
        f"{-100 * pairs['gated_without_text']['acc2_delta']:.2f} 个百分点，新融合模型下降 "
        f"{-100 * pairs['fusion_without_text']['acc2_delta']:.2f} 个百分点。"
        "缺文字时能答对多少和移除文字会损失多少，是两个不同的问题。",
        "",
        f"新融合在完整条件下的 MAE 为 {_num(fusion['complete']['mae'])}，"
        f"同一文字分支单独使用时为 {_num(text['complete']['mae'])}。"
        "额外使用了英文预训练模型，需通过相同文字分支的对照才能判断音画本身的作用。",
        "",
        "## 八种输入条件",
        "",
        "每列对应同一批片段。随机缺失时，每一路分别按给定概率被遮住，三路都缺的片段也计分。"
        "原模型和新模型的 MAE 都越小越好。",
        "",
        "| 条件 | 原门控 Acc2 | 新融合 Acc2 ± 标准差 | 文本分支 Acc2 | 音画分支 Acc2 | 原 MAE | 新 MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in versus_old:
        row, old = fusion[key], gated[key]
        lines.append(
            f"| {LABELS[key]} | {_pct(old['acc2'])} | {_pct(row['acc2'])} ± {_pct(row['acc2_std'])} "
            f"| {_pct(text[key]['acc2'])} | {_pct(models['av_only'][key]['acc2'])} "
            f"| {_num(old['mae'])} | {_num(row['mae'])} |"
        )
    lines += [
        "",
        "分支列只允许使用该分支在这一行仍可见的输入。比如在缺文字的行，文本分支没有字幕可读。"
        "标准差描述三次训练的波动。",
        "",
        "## 消融实验：每次关掉几路输入",
        "",
        "| 新融合模型的输入 | Acc2 | 平衡准确率 | 加权 F1 | MAE | RMSE | 相关系数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("complete", "text_only", "missing_text", "audio_only", "vision_only"):
        row = fusion[key]
        lines.append(
            f"| {LABELS[key]} | {_pct(row['acc2'])} | {_pct(row['balanced_acc2'])} "
            f"| {_pct(row['f1'])} | {_num(row['mae'])} | {_num(row['rmse'])} | {_num(row['corr'])} |"
        )
    lines += [
        "",
        "## 差距有多稳定？",
        "",
        "下表按前者减后者计算，方括号内是 95% 置信区间。Acc2 变化为正表示答对更多，"
        "MAE 变化为负表示打分更接近真实值。",
        "",
        "| 对照 | Acc2 变化（百分点） | MAE 变化 |",
        "|---|---:|---:|",
    ]
    for title, comparison in [
        ("三路齐全，新融合减原门控", versus_old["complete"]),
        ("缺文字，新融合减原门控", versus_old["missing_text"]),
        ("随机缺 70%，新融合减原门控", versus_old["random_0.7"]),
        ("三路齐全，新融合减同一文本分支", versus_text),
        ("新融合，缺文字减齐全", pairs["fusion_without_text"]),
        ("原门控，缺文字减齐全", pairs["gated_without_text"]),
    ]:
        lines.append(f"| {title} | {_delta(comparison)} | {_delta(comparison, 'mae')} |")
    ref = versus_old["complete"]
    lines += [
        "",
        f"同一视频里的话往往有关联。我们把 {ref['n_videos']} 个视频各当作一袋片段，"
        f"每次有放回地抽取相同袋数，两种模型一起评同一批片段，重复 {ref['n_boot']} 次。"
        "保留差值分布中间的 95%。区间跨零时，换一批视频就可能改变高下。"
        "这些区间固定了训练结果和缺失方式，只反映视频抽样的波动，未做多重比较校正。",
        "",
        "## 读数方法与局限",
        "",
        f"- **Acc2** 看好评、差评的方向。在 {summary['n']} 条片段中，"
        f"只对 {summary['n_nonzero']} 条真实评分非零的片段计算分类指标。预测大于零算正，等于零算负。",
        "- **平衡准确率** 让好评、差评各占一半。**加权 F1** 先兼顾每类猜得准不准、有多少漏掉，再按各类真实数量加权。",
        "- **MAE** 看平均差几分。**RMSE** 对大错更敏感。**相关系数** 越接近 1，预测越能跟着真实评分一起升降。"
        "这三项保留中性片段。常量预测的相关系数无定义，表中只平均可计算的值，无有效值标为“—”。",
        f"- 音画模型 `{config['av']}`，文本模型 `{config['text']}`，融合方式 `{config['mode']}`，音画系数 α = {config['alpha']:g}，"
        f"训练设备为 {hardware}。按种子 11、22、33 分别计分后取平均。选型使用验证集，测试集只作最终比较。",
        "- 85% 目标只针对三路齐全的情况。若提升来自文字分支，仍不能说模型已摆脱文字依赖。"
        "预先按词对齐的音画特征也无法完整模拟真实录音或视频丢失。",
        "",
        "逐次成绩见 [metrics.csv](metrics.csv)，均值和标准差见 [summary.json](summary.json)，"
        "配对差值见 [paired.json](paired.json)。数据文件中的准确率用 0 到 1 表示。",
    ]
    return "\n".join(lines) + "\n"


def write_report(output, y, ids, predictions, selection, root="results/mvp"):
    """Compare ordered [3, N] predictions against archived gated runs."""
    y, ids = np.asarray(y), np.asarray(ids)
    old_y, old_ids, gated = baseline(root=root, seeds=SEEDS)
    if not np.array_equal(ids, old_ids) or not np.array_equal(y, old_y):
        raise ValueError("Clip IDs and labels must match the frozen baseline in order")
    if y.ndim != 1 or ids.shape != y.shape or len(np.unique(ids)) != y.size:
        raise ValueError("Each clip must have one unique ID and one label")
    counts = (int((y < 0).sum()), int((y > 0).sum()))
    if min(counts) == 0:
        raise ValueError("Both sentiment classes are required for this comparison")
    if set(predictions) != {"fusion", "text_only", "av_only"}:
        raise ValueError("Supply fusion, text_only, and av_only predictions")
    config = {key: selection[key] for key in ("av", "text", "device")}
    config["mode"] = selection.get("mode", "blend")
    config["alpha"] = float(selection["alpha"])
    if config["device"] not in ("cuda", "cpu") or not np.isfinite(config["alpha"]):
        raise ValueError("Invalid device or fusion coefficient")
    conditions = list(make_conditions(len(y)))
    models = {"gated": gated, **predictions}
    rows, averages = [], {}
    for name, by_condition in models.items():
        required = conditions + (["audio_only", "vision_only", "text_only"] if name == "fusion" else [])
        if set(by_condition) != set(required):
            raise ValueError(f"Unexpected or missing conditions for {name}")
        averages[name] = {}
        for condition in required:
            scores = np.asarray(by_condition[condition])
            if scores.shape != (len(SEEDS), len(y)):
                raise ValueError(f"Expected ordered predictions of shape (3, N) for {name}/{condition}")
            runs = [
                dict(model=name, condition=condition, seed=seed, **summarize(y, values))
                for seed, values in zip(SEEDS, scores)
            ]
            rows.extend(runs)
            averages[name][condition] = _average(runs)

    fusion = models["fusion"]
    pairs = {
        "fusion_vs_" + name: {
            key: paired(y, models[name][key], fusion[key], ids) for key in conditions
        }
        for name in ("gated", "text_only", "av_only")
    }
    for name in ("fusion", "gated"):
        model = models[name]
        pairs[name + "_without_text"] = paired(y, model["complete"], model["missing_text"], ids)
    summary = dict(
        models=averages, seeds=list(SEEDS), selection=config, n=int(y.size),
        n_nonzero=sum(counts), majority_fraction=max(counts) / sum(counts), target=TARGET,
        meets_target=averages["fusion"]["complete"]["acc2"] >= TARGET,
    )
    report = _markdown(summary, pairs)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for filename, data in (("summary.json", summary), ("paired.json", pairs)):
        (folder / filename).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    (folder / "ROBUST_REPORT.md").write_text(report, encoding="utf-8")
    return summary
