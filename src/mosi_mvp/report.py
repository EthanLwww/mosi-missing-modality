"""Generate a Chinese experiment report from saved measurements, not estimates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


LABELS = {
    "train_median": "Training-median prior",
    "text": "Text only", "audio": "Audio only", "vision": "Vision only",
    "concat": "Concat", "concat_dropout": "Concat + modality dropout",
    "concat_md": "Concat + modality dropout", "gated": "Gated + modality dropout",
    "gated_no_dropout": "Gated, no modality dropout", "gated_full": "Gated, no modality dropout",
}
CONDITION_LABELS = {
    "complete": "Complete", "missing_text": "No text", "missing_audio": "No audio",
    "missing_vision": "No vision", "random_0.1": "Random 10%", "random_0.3": "Random 30%",
    "random_0.5": "Random 50%", "random_0.7": "Random 70%",
}
CONDITION_ZH = {
    "complete": "完整", "missing_text": "缺文本", "missing_audio": "缺声音",
    "missing_vision": "缺画面", "random_0.1": "随机10%", "random_0.3": "随机30%",
    "random_0.5": "随机50%", "random_0.7": "随机70%",
}


def _json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _number(value, digits=3):
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _cell(row, metric):
    if row is None:
        return "—"
    mean, std = row.get(f"{metric}_mean"), row.get(f"{metric}_std")
    return "—" if mean is None else f"{_number(mean)} ± {_number(std)}"


def _escape(value):
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers, rows):
    lines = ["| " + " | ".join(map(_escape, headers)) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(_escape, row)) + " |" for row in rows)
    return "\n".join(lines)


def _figures(run_dir, models, conditions, lookup):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = run_dir / "figures"
    target.mkdir(exist_ok=True)
    random_conditions = ["complete"] + sorted((c for c in conditions if c.startswith("random_")), key=lambda c: float(c.split("_")[1]))
    rates = [0.0 if c == "complete" else float(c.split("_")[1]) for c in random_conditions]
    primary = [m for m in models if m in ("train_median", "text", "audio", "vision", "concat", "gated")]
    extra = [m for m in models if m not in primary]
    ablations = [m for m in models if m in ("concat", "gated") or m in extra]
    groups = [("Main comparison", primary or models)]
    if extra:
        groups.append(("Fusion / dropout ablations", ablations))
    fig, axes = plt.subplots(len(groups), 2, figsize=(13.5, 4.5 * len(groups)), squeeze=False)
    palette = plt.get_cmap("tab10")
    colors = {name: palette(i % 10) for i, name in enumerate(models)}
    styles = {name: ("--" if name in ("text", "audio", "vision") else ":" if name in extra else "-") for name in models}
    for group_index, (group_name, group_models) in enumerate(groups):
        for column, metric in enumerate(("mae", "pearson")):
            axis = axes[group_index, column]
            for name in group_models:
                means = np.asarray([lookup.get((name, condition), {}).get(f"{metric}_mean", np.nan) for condition in random_conditions], dtype=float)
                deviations = np.asarray([lookup.get((name, condition), {}).get(f"{metric}_std", np.nan) for condition in random_conditions], dtype=float)
                axis.plot(rates, means, marker="o", markersize=4, linewidth=1.8, linestyle=styles[name], color=colors[name], label=LABELS.get(name, name))
                axis.fill_between(rates, means - deviations, means + deviations, color=colors[name], alpha=0.08, linewidth=0)
            axis.set_title(f"{group_name}: {'MAE (lower is better)' if metric == 'mae' else 'Pearson r (higher is better)'}")
            axis.set_xlabel("Independent modality missing probability")
            axis.set_ylabel("MAE" if metric == "mae" else "Pearson r")
            axis.set_xticks(rates, [f"{rate:.0%}" for rate in rates])
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8, loc="best", framealpha=0.85)
    fig.suptitle("CMU-MOSI: fixed test samples and shared missingness masks\nMean across training seeds; shaded band = sample standard deviation", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(target / "metrics.png", dpi=180)
    plt.close(fig)

    matrix = np.asarray([[lookup.get((model, condition), {}).get("mae_mean", np.nan) for condition in conditions] for model in models], dtype=float)
    fig, axis = plt.subplots(figsize=(max(10.5, len(conditions) * 1.25), max(4.2, len(models) * 0.55 + 1.5)))
    image = axis.imshow(matrix, cmap="YlOrRd", aspect="auto")
    axis.set_xticks(range(len(conditions)), [CONDITION_LABELS.get(c, c) for c in conditions], rotation=20, ha="right")
    axis.set_yticks(range(len(models)), [LABELS.get(m, m) for m in models])
    axis.set_title("Test MAE across complete and missing-modality conditions (mean across seeds)")
    threshold = (np.nanmin(matrix) + np.nanmax(matrix)) / 2
    for i in range(len(models)):
        for j in range(len(conditions)):
            axis.text(j, i, _number(matrix[i, j]), ha="center", va="center", fontsize=9, color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(image, ax=axis, label="MAE (lower is better)", shrink=0.85)
    fig.tight_layout()
    fig.savefig(target / "conditions.png", dpi=180)
    plt.close(fig)


def _examples(run_dir, prepared_path, config):
    prediction_path = run_dir / "test_predictions.npz"
    if not prediction_path.exists():
        return "未保存逐样本预测，无法生成案例。"
    prepared_path = Path(prepared_path)
    if prepared_path.is_dir():
        prepared_path /= "pooled_features.npz"
    with np.load(prediction_path, allow_pickle=False) as archive:
        predictions = {name: archive[name] for name in archive.files}
    prepared = {}
    if prepared_path.exists():
        with np.load(prepared_path, allow_pickle=False) as archive:
            prepared = {name: archive[name] for name in ("test_y", "test_id", "test_raw_text") if name in archive.files}
    y = predictions.get("y", predictions.get("test_y", prepared.get("test_y")))
    ids = predictions.get("id", predictions.get("test_id", prepared.get("test_id")))
    raw_text = predictions.get("raw_text", predictions.get("test_raw_text", prepared.get("test_raw_text")))
    if y is None:
        return "预测文件缺少标签，未生成案例。"
    y = np.asarray(y).reshape(-1)
    if ids is None:
        ids = np.arange(len(y))
    if raw_text is None:
        raw_text = [""] * len(y)
    seed = config.get("seeds", [0])[0]
    sections = [f"以下案例来自 gated 模型的第一个训练种子 {seed}。每个条件按绝对误差选择最小和最大各两例，属于测试后的描述性分析，不代表随机抽样，也不用于改选模型。原文只是解释资料，模型的实际输入是预提取特征。"]
    for condition in ("complete", "missing_text"):
        key = f"gated__{seed}__{condition}"
        if key not in predictions:
            candidates = sorted(k for k in predictions if k.startswith("gated__") and k.endswith(f"__{condition}"))
            if not candidates:
                continue
            key = candidates[0]
        predicted = np.asarray(predictions[key]).reshape(-1)
        if predicted.shape != y.shape:
            raise ValueError("Saved predictions and targets have different lengths")
        error = np.abs(predicted - y)
        order = np.argsort(error, kind="stable")
        rows = []
        for label, indices in (("低误差", order[:2]), ("高误差", order[-2:][::-1])):
            for index in indices:
                rows.append([label, ids[index], _number(y[index]), _number(predicted[index]), _number(error[index]), raw_text[index]])
        sections.extend([f"### {CONDITION_ZH.get(condition, condition)}", _table(["类型", "片段ID", "真实分数", "预测分数", "绝对误差", "原文"], rows)])
    sections.append("低误差案例说明这些片段上预测接近标签，高误差案例表明均值池化与小型融合器仍可能误判强烈情绪或依赖语境的表达。缺文本条件只能从声音和画面特征推断；这里不能仅凭原文判断失败原因，也不能把个别案例当作总体提升的证据。")
    return "\n\n".join(sections)


def generate_report(run_dir, prepared_path) -> None:
    """Write REPORT.md and two PNG figures from a completed experiment directory."""
    run_dir = Path(run_dir)
    config = _json(run_dir / "config.json", {})
    # A caller may store a wrapper rather than the raw CLI configuration.
    config = config.get("config", config)
    metadata = _json(run_dir / "data_metadata.json", {})
    summary = _json(run_dir / "summary.json", [])
    records = _json(run_dir / "records.json", [])
    training = _json(run_dir / "training.json", [])
    condition_data = _json(run_dir / "conditions.json", {})
    if not summary or not records:
        raise ValueError("A completed run with summary.json and records.json is required")
    models = list(config.get("models") or [])
    models.extend(model for model in dict.fromkeys(row["model"] for row in records) if model not in models)
    conditions = list(dict.fromkeys(row["condition"] for row in records))
    lookup = {(row["model"], row["condition"]): row for row in summary}
    _figures(run_dir, models, conditions, lookup)

    split_rows, pool_rows = [], []
    for split, details in metadata.get("splits", {}).items():
        split_rows.append([split, details.get("n_samples", "—")])
        for modality, info in details.get("modalities", {}).items():
            pool_rows.append([split, modality, str(info.get("raw_shape", "—")), info.get("pooling_mask", "—"), info.get("raw_nonfinite_values_replaced", "—"), info.get("empty_sequences", "—")])
    seeds = config.get("seeds", sorted({row.get("seed") for row in records if row.get("seed") is not None}))
    n_test = next((row.get("n") for row in records if "n" in row), metadata.get("splits", {}).get("test", {}).get("n_samples", "—"))
    condition_rows = []
    for condition in conditions:
        row = next(row for row in records if row["condition"] == condition)
        condition_rows.append([CONDITION_ZH.get(condition, condition), row.get("n", n_test), _number(row.get("missing_rate")), row.get("all_missing_count", "—")])
    metric_tables = []
    for metric, title in (("mae", "MAE（越低越好）"), ("pearson", "Pearson r（越高越好）")):
        rows = [[model] + [_cell(lookup.get((model, condition)), metric) for condition in conditions] for model in models]
        metric_tables.extend([f"### {title}", _table(["模型"] + [CONDITION_ZH.get(c, c) for c in conditions], rows)])

    complete_values = [(lookup[(model, "complete")]["mae_mean"], model) for model in models if (model, "complete") in lookup]
    complete_best = min(complete_values)
    macro = [(float(np.mean([lookup[(model, condition)]["mae_mean"] for condition in conditions])), model) for model in models if all((model, c) in lookup for c in conditions)]
    macro_best = min(macro)
    findings = [f"完整输入条件下，本次 MAE 最低的是 `{complete_best[1]}`，均值为 {complete_best[0]:.3f}。对全部 {len(conditions)} 个测试条件等权平均后，`{macro_best[1]}` 的宏平均 MAE 最低，为 {macro_best[0]:.3f}。这两项是本次测量的描述，不代表统计显著性。"]
    if "gated" in models and "concat" in models:
        comparison = []
        for condition in conditions:
            gate = lookup[("gated", condition)]["mae_mean"]
            concat = lookup[("concat", condition)]["mae_mean"]
            comparison.append((condition, gate - concat))
        improved = sum(delta < 0 for _, delta in comparison)
        findings.append(f"`gated` 相对 `concat` 在 {improved}/{len(comparison)} 个条件的 MAE 更低。各条件的差值（gated − concat）如下，负值表示 gated 更好。")
        findings.append(_table(["条件", "MAE差值"], [[CONDITION_ZH.get(c, c), f"{delta:+.3f}"] for c, delta in comparison]))
        if improved < len(comparison):
            findings.append("融合改进没有在所有条件上占优。门控额外增加参数，模态丢弃改变了训练分布，均可能与完整条件的准确率形成取舍；现有对照只支持描述这些取舍，不能单独证明其因果机制。")
    if "text" in models and "gated" in models:
        gap = lookup[("gated", "complete")]["mae_mean"] - lookup[("text", "complete")]["mae_mean"]
        findings.append(f"完整条件下，`gated` 相比文本单模态的 MAE 差值为 {gap:+.3f}。额外模态是否带来收益应根据这个实际差值判断，不能预设多模态必然优于文本。")
    if all(model in models for model in ("concat", "concat_dropout", "gated_no_dropout", "gated")):
        ablation_rows = []
        for condition in conditions:
            concat_delta = lookup[("concat_dropout", condition)]["mae_mean"] - lookup[("concat", condition)]["mae_mean"]
            gated_delta = lookup[("gated", condition)]["mae_mean"] - lookup[("gated_no_dropout", condition)]["mae_mean"]
            structure_delta = lookup[("gated", condition)]["mae_mean"] - lookup[("concat_dropout", condition)]["mae_mean"]
            ablation_rows.append([CONDITION_ZH.get(condition, condition), f"{concat_delta:+.3f}", f"{gated_delta:+.3f}", f"{structure_delta:+.3f}"])
        findings.extend(["消融表中，前两列在各自架构内比较模态丢弃，最后一列在均使用模态丢弃时比较架构。差值均为前者减后者，负值表示前者 MAE 更低。模型容量不同，因此架构比较同时包含参数规模变化，不能解释为门控操作本身的纯因果效应。", _table(["条件", "concat_dropout − concat", "gated − gated_no_dropout", "gated − concat_dropout"], ablation_rows)])
    if "gated" in models and "train_median" in models and ("gated", "missing_text") in lookup:
        gate = lookup[("gated", "missing_text")]["mae_mean"]
        median = lookup[("train_median", "missing_text")]["mae_mean"]
        findings.append(f"缺文本时，`gated` 的 MAE 为 {gate:.3f}，训练中位数参照为 {median:.3f}。这说明本次剩余声音与画面特征的融合{'没有优于' if gate >= median else '优于'}恒定先验。MAE 和 Pearson 衡量的性质不同，降低 MAE 也不保证相关系数同步提高。")

    training_table = ""
    if training:
        training_table = _table(["模型", "种子", "最佳轮次", "实际轮次", "最佳验证宏MAE", "秒", "参数量"], [[r.get("model"), r.get("seed"), r.get("best_epoch", "—"), r.get("epochs", "—"), _number(r.get("best_val_mae")), _number(r.get("seconds"), 1), r.get("param_count", "—")] for r in training])
    device = config.get("device", "见 config.json")
    execution = "本次在本机 CPU 上完成训练与评测。" if str(device).lower().startswith("cpu") else f"本次训练设备为 `{device}`，具体执行配置保存在 config.json。"
    config_table = _table(["配置", "值"], [[key, json.dumps(value, ensure_ascii=False)] for key, value in config.items() if key != "source_sha256"])
    report = f"""# 项目6：模态缺失下的多模态情感分析 MVP

## 目标与交付

使用 CMU-MOSI 固定划分的文本、声音和画面预提取特征，以及逐样本可用性掩码，预测 −3 到 +3 的连续情感分数。代码覆盖单模态、特征拼接、自选门控融合及模态丢弃对照，报告完整、逐一缺失、不同随机缺失率的 MAE 与 Pearson。所有表格和图均由本目录保存的真实预测生成。

{execution}

## 数据与处理

特征来自课程指定的 CMU-MOSI 社区镜像，使用 MMSA `aligned_50.pkl`。输入文件 SHA-256：`{metadata.get('feature_sha256', '见 data_metadata.json')}`。与 MMSA 发布的 aligned_50 校验值一致：`{metadata.get('matches_mmsa_published_aligned_50_sha256', '未记录')}`。

{_table(['固定划分', '片段数'], split_rows)}

片段 ID 重叠检查：{metadata.get('id_overlap_check', '见 data_metadata.json')}。保留原始 train/valid/test 成员，不重新随机拆分。各模态先排除填充帧做时间均值池化，再使用训练集各维均值与标准差归一化；标准差小于 1e-6 的维度将标准差置为 1。验证集和测试集不参与归一化拟合。非有限特征值在池化前替换为零，空序列在池化阶段映射为零向量，随后经过训练集标准化，数值通常不再全为零。具体处理计数如下。

{_table(['划分', '模态', '原始形状', '池化掩码来源', '替换非有限值数', '空序列数'], pool_rows)}

池化后维度：`{json.dumps(metadata.get('input_dims', {}), ensure_ascii=False)}`。文本来自 MMSA 已提取的 BERT 表示，骨干冻结，本项目只训练小型回归器。预提取文件决定特征来源；本 MVP 没有重新处理原始视频、音频或重新微调 BERT。完整条件表示不额外移除模态；源文件内原有的空特征序列仍按上述流程处理，不会被额外移除样本或改写为合成缺失。

## 技术路径

1. 下载并验证课程指定 MMSA 特征文件，保存固定划分、ID 与情感标签。
2. 对文本、声音、画面分别做带填充掩码的时间池化，只用训练集拟合标准化参数。
3. 训练文本、声音、画面单模态回归器。缺失其唯一输入时输出训练标签初始化的可学习先验。
4. 拼接基线将缺失模态置零，并拼接显式的三位可用性掩码，经过小型 MLP 回归。
5. 门控融合先将各模态映射到同一隐藏维度，再用依赖可用性掩码的权重对现有模态加权。缺失模态权重严格为零，全缺失样本直接使用可学习先验。输出使用 `3*tanh(raw/3)` 限定在标注范围。
6. `gated` 和 `concat_dropout` 训练时施加模态丢弃：每行先从 Uniform(0, {config.get('modality_dropout_max', 0.7)}) 抽取丢弃概率，再独立丢弃各模态，同时以 {config.get('complete_training_fraction', 0.2):.0%} 的概率强制保留该行全部模态。`gated_no_dropout` 与 `concat` 不做模态丢弃，分别用于比较结构与训练策略。`train_median` 是恒定输出训练标签中位数的无需训练参照，其多种子副本不代表独立训练。
7. 训练使用 L1 损失和 AdamW。标量回退先验单独分组，权重衰减设为 0，避免没有缺失输入的训练也使先验漂移；仅使用完整训练输入的模型，其回退先验保持训练标签中位数。每轮在固定的 {len(conditions)} 个验证条件上计算 MAE，按条件等权的宏平均 MAE 选择检查点，并按耐心值早停。验证缺失掩码种子为 {config.get('validation_mask_seed', 2025)}，测试为 {config.get('test_mask_seed', 2026)}。测试结果没有用于选轮次或继续调参。
8. 加载各模型的最佳验证检查点，在同一批 {n_test} 个测试片段及共享的测试缺失掩码上评测，保存逐样本预测、检查点和汇总表。

损失函数、优化器参数与训练种子等完整配置如下。训练随机种子为 `{seeds}`；结果的标准差是跨训练种子的样本标准差，不是置信区间。固定一组测试缺失掩码意味着本次没有估计不同缺失抽样之间的不确定性。

{config_table}

{training_table}

## 缺失协议与公平比较

掩码列顺序固定为文本、声音、画面，1 表示可用。逐一缺失对每个片段移除同一模态。随机条件对每个片段的每个模态独立以给定概率丢弃，多个缺失率共享一组均匀随机数，从而缺失集合嵌套。所有模型共用同一掩码，保持相同测试样本及顺序。全缺失样本不删除、不重抽，它们的占比随缺失率增加。

{_table(['测试条件', '固定样本数', '实际缺失比例', '全缺失片段数'], condition_rows)}

MAE 对所有片段计算。Pearson 对全部预测与标签计算；预测或标签为常量时相关系数无定义，表中记为“—”，不会填成 0。随机缺失率是每个模态的缺失概率，而不是“至少缺一个模态”的片段比例。合成缺失使用与情绪独立的随机机制，不代表现实中的所有传感器故障。

## 测试结果

表格为跨种子均值 ± 样本标准差。常量预测对应的 Pearson 在汇总时单独计数，详见 summary.json 的 pearson_runs。

{(chr(10) * 2).join(metric_tables)}

![各缺失概率下的 MAE 与 Pearson](figures/metrics.png)

主比较与模态丢弃消融分开绘制。浅色范围表示训练种子间标准差。

![全部条件下的 MAE](figures/conditions.png)

## 结果分析

{(chr(10) * 2).join(findings)}

## 成功与失败案例

{_examples(run_dir, prepared_path, config)}

## 适用范围与局限

本 MVP 适用于已有 MMSA 特征和显式可用性掩码的离线情感回归。推理需要与训练相同的特征提取与归一化，不直接接收任意原始视频。均值池化节省训练成本，同时丢失时序、局部对齐和片段内部情绪变化。CMU-MOSI 规模较小，单个数据集上的结果不能证明跨语言、跨说话人或跨域鲁棒性。全缺失时先验只能表达整体分布，无法恢复具体片段情绪。种子数量有限，本报告没有做显著性检验。

## 可追溯材料与 AI 使用说明

`config.json`、`data_metadata.json`、`conditions.json` 保存设置与数据处理信息；`records.json` 保存逐种子指标；`summary.json` 保存聚合结果；`training.json` 保存训练记录；`test_predictions.npz` 保存逐片段预测；`checkpoints/` 保存最佳验证检查点。运行方式见项目 README。

本 MVP 的代码实现、实验编排、图表与报告文本使用 AI 辅助完成。报告中的指标来自实际运行。正式提交时，成员姓名与个人分工应由项目组据实补充；本报告不虚构成员贡献。

## 来源

- [课程指定的 CMU-MOSI 社区镜像](https://hf-mirror.com/datasets/tamb2203579/CMU-MOSI)
- [同一数据仓库的 Hugging Face 页面](https://huggingface.co/datasets/tamb2203579/CMU-MOSI)
- [MMSA 作者仓库：数据和特征说明](https://github.com/thuiar/MMSA#2-datasets)
- [CMU-MOSI 原论文：MOSI: Multimodal Corpus of Sentiment Intensity and Subjectivity Analysis in Online Opinion Videos](https://arxiv.org/abs/1606.06259)
"""
    (run_dir / "REPORT.md").write_text(report, encoding="utf-8")
