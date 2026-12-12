# 项目 6：模态缺失下的多模态情感分析 MVP

按照课程 `Final_PJ.pptx` 第 10 页实现，并覆盖第 12–13 页的实验与交付要求。输入是 CMU-MOSI / MMSA 预提取的文本、声音、画面特征及三个可用性标记，输出为 −3 到 +3 的情感分数。

## 第二轮实验结果

正式测试集完整输入的 **Acc2 为 87.65% ± 0.15%**，MAE 为 0.646。三次训练分别答对 575、576、574 条非中性片段，每次共 656 条。移除文字后，准确率由原来的 50.25% 升至 58.23%。新版只读文字时也有 87.45%，因此完整输入的提升主要来自更强的文字分支。移除文字造成的降幅仍有 29.42 个百分点。

| 测试情形 | 旧门控 Acc2 | 新融合 Acc2 | 旧 MAE | 新 MAE |
| --- | ---: | ---: | ---: | ---: |
| 完整输入 | 77.85% | 87.65% | 0.959 | 0.646 |
| 缺文字 | 50.25% | 58.23% | 1.487 | 1.383 |
| 随机缺 30% | 67.73% | 77.44% | 1.185 | 0.915 |
| 随机缺 70% | 55.23% | 60.11% | 1.352 | 1.206 |

[Word 追加报告](results/robust/selected/ROBUST_REPORT.docx) · [在线阅读与置信区间](results/robust/selected/ROBUST_REPORT.md) · [训练与复现](results/robust/METHOD.md) · [逐次结果](results/robust/selected/metrics.csv)

![三次训练的平均 Acc2 随每路随机缺失概率变化](results/robust/selected/robustness.png)

只需安装 NumPy 并运行 `python scripts/check_robust_results.py` 即可从保存的预测核对 105 行指标，无需下载原始数据。

第二轮增加三种冻结英文情感编码器和独立音画分支。请按[第二轮流程](results/robust/METHOD.md)运行。下文保留第一版 MVP 的演示、原报告、复现命令及基线结果，方便在相同划分上对照。

## 第一版报告与项目下载

- [正式 PJ 报告（Word）](results/mvp/PJ_REPORT.docx) · [在线阅读（Markdown）](results/mvp/PJ_REPORT.md)
- [汇报提纲与答辩指南](results/mvp/PRESENTATION_GUIDE.md) · [全部实验指标](results/mvp/summary.csv)
- [下载公开项目包](https://github.com/EthanLwww/mosi-missing-modality/releases/latest)

公开包包含代码、检查点、预测分数、评测记录和报告。CMU-MOSI 输入特征请按下文从数据源下载并校验。离线演示与逐片段预测保留分数，片段原文请查阅数据源。

## 第一版交付

- `results/mvp/PJ_REPORT.docx`：按课件最后一页整理的正式 PJ 报告，含任务、数据、方法、结果图表、失败案例、局限、贡献占位与引用；Markdown 源稿为同目录 `PJ_REPORT.md`。
- `results/mvp/PRESENTATION_GUIDE.md`：配套汇报内容、逐页讲稿、可选演示步骤与 12 个实现答辩问题。8 页、8 分钟是排练建议，并非课件规定。
- `results/mvp/demo.html`：离线交互演示，切换测试片段、模型和任意可用性组合。展示真实 checkpoint 的单种子预测。
- `results/mvp/REPORT.md`：中文实验报告，含完整指标、消融、成功/失败案例、局限与引用。
- `results/mvp/ELI5_REPORT.md`：面向初学者的技术栈、题目要求、实验成绩和指标参数解释；补算数据见同目录 `ELI5_METRICS.json`。
- `results/mvp/summary.csv`：3 个训练种子的均值与样本标准差。
- `results/mvp/metrics.csv`：每个模型、种子、缺失条件的原始指标。
- `results/mvp/checkpoints/`：21 个已训练模型，支持重新推理。
- `data/processed/`：下载数据并执行 `prepare` 后生成的池化特征。随附的 `metadata.json` 记录本次实验数据的版本和处理方式。
- `tests/`：数据泄漏、掩码隔离、全缺失、可复现训练及推理接口的测试。
- `mosi_mvp_public.zip`：GitHub Release 附件，包含代码、模型、报告和可核对的实验结果。

这是基于冻结特征的研究 MVP。它支持特征文件推理，没有实现从任意视频实时提取 BERT/音频/视觉特征的流程。MMSA 特征来源与作者校验值见 [MMSA](https://github.com/thuiar/MMSA#2-datasets)，原始任务见 [MOSI 论文](https://arxiv.org/abs/1606.06259)。

## 快速使用（Windows PowerShell）

在本项目目录执行。先按「从头复现」安装依赖并运行下载和 `prepare`；使用已有权重做推理时可以跳过训练。离线演示直接打开即可。

```powershell
# 使用已训练模型预测第 0 条测试片段
.\.venv\Scripts\python.exe -m mosi_mvp.cli predict --index 0 --mask 1 1 1

# 去掉文本，只保留声音和画面
.\.venv\Scripts\python.exe -m mosi_mvp.cli predict --index 0 --mask 0 1 1

# 全部缺失，返回训练先验
.\.venv\Scripts\python.exe -m mosi_mvp.cli predict --index 0 --mask 0 0 0

# 打开无需服务器的演示页
Start-Process .\results\mvp\demo.html

# 测试与重新生成报告
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m mosi_mvp.cli report
```

掩码顺序始终是 **文本、声音、画面**，1 表示可用，0 表示缺失。预测输出中的原文和真值是数据集演示的参考信息，不输入回归模型。

## 从头复现

需要 Python 3.10+，推荐使用 [uv](https://docs.astral.sh/uv/)。Linux 将 `.venv\Scripts\python.exe` 换成 `.venv/bin/python`。

```powershell
uv venv --python 3.10 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -e '.[dev]'

# 下载约 367 MB。严格检查 MMSA 作者发布的 SHA-256 后才接受文件。
.\.venv\Scripts\python.exe scripts\download_data.py
# 如 HF 访问不通，可使用课程给出的镜像：
# .\.venv\Scripts\python.exe scripts\download_data.py --endpoint https://hf-mirror.com

.\.venv\Scripts\python.exe -m mosi_mvp.cli prepare

# 使用新目录，避免覆盖现有实验证据
.\.venv\Scripts\python.exe -m mosi_mvp.cli train --output results/reproduce
.\.venv\Scripts\python.exe -m mosi_mvp.cli report --run results/reproduce
.\.venv\Scripts\python.exe scripts\build_demo.py --run results/reproduce
```

`requirements-lock.txt` 记录此次 Windows CPU 运行的实际版本。若需要在相同平台严格安装：

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe -e . --no-deps
```

默认使用 CPU，全部 21 次小模型训练在本机约一分钟内完成。训练支持 `--device cuda`，但须自行安装匹配服务器的 PyTorch CUDA 版本。

## 技术路径

1. 读取课件第 10 页与统一交付要求，确定回归任务、三类方法与缺失评测协议。
2. 下载课程指定社区镜像中的 MMSA `aligned_50.pkl`。校验 SHA-256：`d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9`，与 MMSA 作者公开值一致。
3. 保留特征文件的 `train / valid / test`，分别为 1284 / 229 / 686 条，检查 ID 不交叉。使用冻结的 768 维 BERT 文本特征、5 维声音特征和 20 维画面特征。
4. 按有效时间步做均值池化。文本使用匹配的 BERT attention mask，包含特殊 token。声音和画面排除零填充；替换非有限值。每维标准化仅拟合训练集，再应用于验证与测试。
5. 用 PyTorch 训练文本、声音、画面单模态 MLP，以及零填充特征与可用性掩码拼接的 MLP。自选方法是每模态投影、掩码条件门控与加权融合，缺失模态权重严格为零。
6. 对门控模型训练时加入模态丢弃：每条样本采样 `p~Uniform(0,0.7)`，各模态按 p 独立丢弃，并强制 20% 的样本完整。全缺失样本保留，走可学习先验。另训练 `concat_dropout`、`gated_no_dropout`，区分训练策略与融合结构的贡献。
7. 固定隐藏维度 64、神经元 dropout 0.2、AdamW、L1 损失及 3 个种子 11/22/33。先验初始化为训练标签中位数，并排除权重衰减。只用验证集 8 个预设条件的宏平均 MAE 早停选 checkpoint，最多 120 轮、patience 18。所有模型训练完成后统一读取测试指标。
8. 测试保留相同 686 条样本，所有模型共享掩码：完整、去文本、去声音、去画面，以及独立模态缺失概率 10%/30%/50%/70%。随机率共享同一组随机数，形成嵌套缺失。保留全缺失片段，报告实际缺失率、MAE 与 Pearson。Pearson 无定义时保存为 null，不编造 0。
9. 导出逐种子指标、均值和标准差、预测、共享掩码、模型权重、训练日志、配置和源码哈希，生成中文报告、图表和离线演示。

随机缺失概率针对每个模态独立定义，**不是**有缺失片段所占比例。本次只固定一套测试缺失掩码，跨种子的标准差表示训练随机性，不涵盖掩码变化或测试样本抽样的不确定性。

## 外部特征推理

外部 `.npz` 文件可以只包含被标记为可用的模态。键为 `text`、`audio`、`vision`，值为原始尺度的 `(D,)` 池化向量或 `(T,D)` 序列，D 分别为 768、5、20。必须与本次 MMSA 特征的定义和尺度兼容，不能直接用其他提取器同维度的输出替代。

序列可提供 `{modality}_attention_mask`，形状为 `(T,)`，控制池化；未提供时按非零时间步池化。特征由已有训练集统计量标准化，外部文件不得预先标准化。

```powershell
.\.venv\Scripts\python.exe -m mosi_mvp.cli predict --features my_clip.npz --mask 1 0 1
```

## 关键文件

| 文件 | 作用 |
| --- | --- |
| `src/mosi_mvp/data.py` | 池化、训练集标准化、数据校验 |
| `src/mosi_mvp/models.py` | 单模态、拼接、门控与缺失先验 |
| `src/mosi_mvp/train.py` | 固定实验协议、早停、评测、证据导出 |
| `src/mosi_mvp/evaluation.py` | 共享缺失掩码、指标与跨种子统计 |
| `src/mosi_mvp/predict.py` | 数据集片段与外部特征推理 |
| `src/mosi_mvp/report.py` | 真实结果报告与科研图表 |
| `scripts/build_demo.py` | 从 checkpoint 生成离线演示 |

本次训练使用冻结池化特征，未训练 BERT 或时间序列编码器。小样本、均值池化、随机缺失与真实设备故障的差异都限制结果的外推。完整条件没有额外模拟删除，但原始特征中训练和测试各有一条全零视觉序列，详情见元数据。

## 贡献与 AI 使用说明

本 MVP 使用 Codex 辅助完成需求提取、代码实现、自动化测试、实验执行和报告整理。报告数字来自真实数据与保存的预测。成员姓名、分工与人工复核情况尚未提供，提交课程作业前请据实补充，确保能解释和修改关键代码。

验证记录为 42 项测试通过。演示预览见 `results/mvp/figures/demo_preview.jpg`。

## 来源

- [课程指定 CMU-MOSI 社区镜像](https://huggingface.co/datasets/tamb2203579/CMU-MOSI/tree/main/Processed)
- [MMSA 作者仓库：特征结构、BERT 来源与 SHA-256](https://github.com/thuiar/MMSA#2-datasets)
- [MMSA 官方数据读取实现](https://github.com/thuiar/MMSA/blob/master/src/MMSA/data_loader.py)
- [MOSI: Multimodal Corpus of Sentiment Intensity and Subjectivity Analysis in Online Opinion Videos](https://arxiv.org/abs/1606.06259)
