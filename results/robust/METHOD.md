# 复现项目 6 的优化实验

本页记录预试流程和正式评估协议。请区分 [测试集正式结果](selected/ROBUST_REPORT.md) 与 [验证集预试](PILOT.md)。原项目的运行方式不受影响。以下命令在仓库根目录执行，使用 Python 3.10 或以上版本。用于模型载入的 PyTorch 需为 2.6 或更高版本，显卡训练需安装对应的 CUDA 构建。

无需重新训练即可核对分数。仅需 NumPy，在仓库根目录执行 `python scripts/check_robust_results.py` 即可从逐片段预测复算 105 行指标，验证模型文件摘要与全缺失回退值。

## 1. 准备开发数据

```bash
python -m pip install -e ".[dev,robust]"
python -m pytest -q
python scripts/download_data.py
python -m mosi_mvp.robust_data --splits train valid --threads 8
```

数据源为 MMSA 的 CMU-MOSI aligned_50。下载器和准备程序都校验原始 SHA-256。首次编码会额外下载约 2.2 GB 预训练权重，修订号和校验值见 [encoders.py](../../src/mosi_mvp/encoders.py)。文本在本机编码，无需发送片段给模型服务。原始数据、特征缓存和上游模型文件不随项目发布。默认只写训练及验证集缓存。

## 2. 复现本次预试

```bash
python -m mosi_mvp.robust_run pilot --device cpu --out tmp/pilot_repro
python -m mosi_mvp.robust_compare --pilot tmp/pilot_repro
python -m mosi_mvp.av_diagnostic --out tmp/pilot_repro/av_diagnostic.json
```

预试采用 Python 3.10.11、PyTorch 2.14.1 CPU、NumPy 2.2.6 和 Transformers 4.57.3。单种子 11，最多 30 轮，输出使用新目录。复算原 gated 时，从同一原始数据的训练均值和标准差重建特征。浮点运算顺序和软件版本可能造成末位差异。

## 3. 锁定三种子模型

```bash
python -m mosi_mvp.robust_run select --device cuda --out results/reproduce/robust
```

此阶段只读 train 和 valid。先比较 5 种音画方案和 3 种文本方案，按各自的验证效用在三个种子上取平均选型。神经网络全批次 AdamW 训练，最多 90 轮，验证效用连续 24 轮没有改善便停止。第 1 轮和偶数轮检查验证表现。解析岭回归无需迭代。音画统计量用训练集标准化并截断到 ±5，预训练模型的正负证据仅缩放，不移动零点。

- 音画效用为平衡准确率 + 0.20 × Pearson − 0.25 × MAE。
- 文本和融合效用为 0.60 × Acc2 + 0.40 × 平衡准确率 + 0.10 × Pearson − 0.25 × MAE。
- 完整条件的效用占 75%，八条件平均效用占 25%。比较加权平均（0.10、0.20、0.30、0.40）、直接加上音画修正、按文字不确定性加入修正（后两者分别用 0.10、0.25、0.50、1.00）。不确定性取 max(0, 1 − |文字分数|)。同一文字分支单独预测作为零修正对照。
- 保存 selection.json、候选分数、训练过程及选中参数。每个种子分别计分，不挑最好的一个。只给定缓存的情况下，训练程序完全不需要原始句子。

本次正式训练在一张 NVIDIA A800 上完成，使用已有 PyTorch 2.0.1+cu118 和 NumPy 1.24.3 运行纯特征训练代码。特征提取、历史基线读取和最终评估使用步骤 2 的 CPU 环境。三种子选型约用 17 秒，峰值张量分配约 105 MiB，不含特征提取、模型下载和 CUDA 上下文。选中参数在 CPU 上重算验证指标时与原值的最大绝对差低于 0.000001。不同系统重建浮点特征可能有末位差异，复现时请对同一批缓存从头执行 select 和 evaluate。

## 4. 最终评估

确认配置和模型已固定后，保留步骤 1 的相同训练和验证缓存，在同一编码环境中继续执行。

```bash
python -m mosi_mvp.robust_data --splits test --threads 8
python -m mosi_mvp.robust_run evaluate --device cpu --out results/reproduce/robust
```

评估可以在 CPU 上完成。程序验证训练和验证数据摘要、模型权重摘要、视频划分、基线片段顺序及真实评分。预试模式不能进入这一步。最终写出 ROBUST_REPORT.md、metrics.csv、summary.json、paired.json 和仅含编号、真值及预测的 predictions.npz。报告中的设备指训练设备。

使用固定测试掩码种子 2026，验证掩码种子 2025。按 11、22、33 各自计算 Acc2 后求平均，分类分母为所有非中性片段，回归包含中性片段。另报告原门控、相同文本分支、音画分支和单独遮挡对照。所有候选均保留全缺失样本，禁止根据测试结果倒选超参数。
