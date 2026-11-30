"""Export an offline clip/mask explorer using real checkpoint predictions.

Run from the project directory:
    python scripts/build_demo.py --data data/processed --run results/mvp
The generated HTML needs no server, external JavaScript, or network connection.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from mosi_mvp.data import load_prepared
from mosi_mvp.models import MODALITIES
from mosi_mvp.predict import predict_clip
from mosi_mvp.train import load_checkpoint, predict_conditions


MODEL_LABELS = {
    "text": "仅文本",
    "audio": "仅声音",
    "vision": "仅画面",
    "concat": "特征拼接",
    "concat_dropout": "特征拼接 + 模态 Dropout",
    "gated_no_dropout": "门控融合（无模态 Dropout）",
    "gated": "缺失感知门控融合",
}


def build_demo(data_path: str | Path, run_path: str | Path, seed: int = 11) -> Path:
    data_path, run_path = Path(data_path), Path(run_path)
    data = load_prepared(data_path)
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    models = config["models"]
    n = len(data["test_y"])
    torch.set_num_threads(2)
    features = {
        modality: torch.from_numpy(data[f"test_{modality}"])
        for modality in MODALITIES
    }
    masks = {
        "".join(map(str, values)): np.tile(np.asarray(values, dtype=bool), (n, 1))
        for values in itertools.product((0, 1), repeat=3)
    }
    predictions, weights, selected_epochs = {}, {}, {}
    for name in models:
        checkpoint = run_path / "checkpoints" / f"{name}_{seed}.pt"
        model, info = load_checkpoint(checkpoint)
        predictions[name] = {
            key: np.round(value.astype(np.float64), 6).tolist()
            for key, value in predict_conditions(model, features, masks).items()
        }
        selected_epochs[name] = info["best_epoch"]
        if hasattr(model, "attention_weights"):
            with torch.no_grad():
                weights[name] = {
                    key: np.round(model.attention_weights(features, torch.from_numpy(mask)).numpy().astype(np.float64), 6).tolist()
                    for key, mask in masks.items()
                }
    payload = {
        "seed": seed,
        "n": n,
        "models": models,
        "modelLabels": MODEL_LABELS,
        "selectedEpochs": selected_epochs,
        "ids": data["test_id"].tolist(),
        "texts": data["test_raw_text"].tolist(),
        "targets": np.round(data["test_y"].astype(np.float64), 6).tolist(),
        "predictions": predictions,
        "weights": weights,
    }
    # Compare exported values with the same inference API used by the CLI.
    checks = [(models[0], "011", 0), (models[-1], "000", 0), (models[-1], "101", n - 1), (models[-1], "111", 0)]
    for name, mask, index in checks:
        reference = predict_clip(data_path, run_path / "checkpoints" / f"{name}_{seed}.pt", "test", index, tuple(map(int, mask)))
        exported = predictions[name][mask][index]
        if not np.isclose(exported, reference["sentiment_score"], atol=2e-6, rtol=0):
            raise AssertionError(f"Demo/CLI mismatch for {name}/{mask}/{index}")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Prevent a literal </script> or HTML from escaping the JSON script element.
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output = run_path / "demo.html"
    output.write_text(HTML.replace("__DATA_JSON__", encoded), encoding="utf-8")
    # Confirm the actual serialized payload round-trips without changing samples.
    serialized = output.read_text(encoding="utf-8").split('<script id="experiment-data" type="application/json">', 1)[1].split("</script>", 1)[0]
    parsed = json.loads(serialized)
    if parsed["ids"] != data["test_id"].tolist() or parsed["n"] != n:
        raise AssertionError("Serialized demo sample alignment changed")
    print(f"Saved {output}: {n} test clips, {len(models)} models, 8 masks, seed={seed}; 4 inference reference checks passed")
    return output


HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CMU-MOSI · 模态缺失情感分析 MVP</title>
<style>
:root{color-scheme:light;--paper:#f5f4ef;--ink:#1c302e;--muted:#65746f;--line:#d7dfd8;--green:#176956;--rust:#aa4e40;--white:#fffefa}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif;line-height:1.6}main{max-width:1160px;margin:0 auto;padding:46px 32px 28px}header{border-bottom:1px solid var(--ink);padding-bottom:24px;margin-bottom:28px}.eyebrow{font-size:12px;font-weight:700;letter-spacing:.16em;color:var(--green)}h1{font-size:32px;letter-spacing:-.04em;line-height:1.35;margin:10px 0 12px}header p{color:var(--muted);max-width:850px;margin:0;font-size:14px}a{color:var(--green);text-underline-offset:4px}.toplinks{display:flex;gap:22px;margin-top:16px;font-size:13px}.workspace{display:grid;grid-template-columns:360px 1fr;gap:36px}.controls{border-right:1px solid var(--line);padding-right:30px}.sectiontitle{font-size:12px;font-weight:700;letter-spacing:.08em;color:var(--muted);margin:0 0 17px}label.field{display:block;font-size:13px;font-weight:600;margin:20px 0 7px}select{width:100%;padding:10px;border:1px solid #bacbc2;border-radius:5px;background:var(--white);color:var(--ink);font:inherit;font-size:13px}.sample-nav{display:flex;gap:8px;margin-top:10px}button{background:transparent;border:1px solid #bacbc2;color:var(--green);border-radius:5px;font:inherit;font-size:12px;padding:6px 11px;cursor:pointer}button:hover{background:#e6eee7}button:disabled{opacity:.4;cursor:default}fieldset{border:0;padding:0;margin:24px 0 0}legend{font-size:13px;font-weight:600;margin-bottom:10px}.toggle{display:flex;align-items:center;gap:10px;padding:9px 0;cursor:pointer;font-size:14px}.toggle span{flex:1}.toggle small{font-size:11px;color:var(--muted)}input[type=checkbox]{accent-color:var(--green);width:17px;height:17px}.hint{font-size:12px;color:var(--muted);line-height:1.7}.maskline{font-family:Consolas,monospace;font-size:12px;color:var(--green);padding-top:8px}.output{min-width:0}.result-top{display:flex;justify-content:space-between;gap:16px;align-items:center}.result-top h2{font-size:18px;margin:0}.seed{font-family:Consolas,monospace;font-size:11px;color:var(--muted)}.scoreline{display:flex;align-items:baseline;gap:18px;margin:14px 0 12px}.score{font-size:76px;line-height:1.25;letter-spacing:-.055em;font-variant-numeric:tabular-nums;font-weight:600}.sentiment{font-size:14px;font-weight:600}.scale{position:relative;margin:18px 4px 9px;height:5px;border-radius:4px;background:linear-gradient(to right,#be7568,#dddccf 50%,#4f9680)}.marker{position:absolute;top:-5px;width:15px;height:15px;border:2px solid var(--white);border-radius:50%;background:var(--ink);transform:translateX(-50%);box-shadow:0 0 0 1px var(--ink)}.scale-labels{display:flex;justify-content:space-between;color:var(--muted);font-size:11px}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin:26px 0 20px;padding:18px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}.metric small{display:block;font-size:11px;color:var(--muted)}.metric strong{display:block;font-size:22px;font-weight:500;font-variant-numeric:tabular-nums;margin-top:2px}.notice{font-size:12px;background:#e8eee5;border-left:3px solid #76a18a;padding:10px 13px;line-height:1.7;min-height:60px}.reference{margin-top:26px}.reference h3,.weights h3{font-size:13px;margin:0 0 8px}.reference p{font-size:14px;margin:0;white-space:pre-wrap;overflow-wrap:anywhere}.reference .hidden-text{font-size:13px;color:var(--muted);font-style:italic}.show-reference{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--muted);margin-top:12px;cursor:pointer}.weights{margin-top:25px}.weight-row{display:grid;grid-template-columns:34px 1fr 46px;align-items:center;gap:12px;font-size:11px;margin:9px 0;color:var(--muted)}.weight-track{height:5px;background:#dce4dc}.weight-fill{height:100%;width:0;background:var(--green)}.weight-value{text-align:right;font-variant-numeric:tabular-nums}footer{margin-top:35px;padding-top:17px;border-top:1px solid var(--line);font-size:11px;color:var(--muted)}footer p{margin:4px 0}.sampleid{font-family:Consolas,monospace;overflow-wrap:anywhere;font-size:11px;color:var(--muted);margin-top:10px}select:focus-visible,button:focus-visible,input:focus-visible,a:focus-visible{outline:2px solid var(--green);outline-offset:3px}@media(max-width:780px){main{padding:25px 20px}.workspace{grid-template-columns:1fr;gap:28px}.controls{border-right:0;border-bottom:1px solid var(--line);padding:0 0 23px}h1{font-size:27px}.score{font-size:66px}.metrics{gap:10px}.toplinks{flex-wrap:wrap;gap:12px 20px}.result-top{align-items:flex-start}} 
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">PROJECT 06 · CMU-MOSI</div>
<h1>模态缺失下的情感分析</h1>
<p>选择一个测试片段，切换文本、声音和画面的可用性，观察模型情感分数的变化。页面使用实际训练检查点提前计算的结果，打开后可完全离线交互。</p>
<nav class="toplinks" aria-label="实验文件"><a href="REPORT.md">实验报告</a><a href="figures/metrics.png">指标对照图</a><a href="figures/conditions.png">缺失条件对照图</a><a href="summary.csv" download>完整结果表</a></nav>
</header>
<div class="workspace">
<aside class="controls">
<h2 class="sectiontitle">实验输入</h2>
<label class="field" for="model">模型</label><select id="model"></select>
<label class="field" for="sample">官方测试集片段</label><select id="sample"></select>
<div class="sample-nav"><button id="previous" type="button">上一个</button><button id="next" type="button">下一个</button><button id="restore" type="button">恢复完整信息</button></div>
<div class="sampleid" id="sampleid"></div>
<fieldset><legend>可用模态</legend>
<label class="toggle"><input type="checkbox" id="text" checked><span>文本</span><small>BERT · 768 维</small></label>
<label class="toggle"><input type="checkbox" id="audio" checked><span>声音</span><small>5 维</small></label>
<label class="toggle"><input type="checkbox" id="vision" checked><span>画面</span><small>20 维</small></label>
</fieldset>
<div class="maskline" id="maskline"></div>
<p class="hint">每次取消一项，都会在模型计算前屏蔽对应特征。三个模态均缺失时，模型回退到仅从训练标签得到的先验。</p>
<p class="hint">本 MVP 接收 MMSA 预提取特征。此页没有上传原始音视频、语音识别或在线特征提取功能。</p>
</aside>
<section class="output" aria-label="预测结果">
<div class="result-top"><h2>预测情感分数</h2><span class="seed" id="runinfo"></span></div>
<div class="scoreline" aria-live="polite"><span class="score" id="score"></span><span class="sentiment" id="sentiment"></span></div>
<div class="scale" aria-hidden="true"><div class="marker" id="marker"></div></div><div class="scale-labels"><span>−3 消极</span><span>0</span><span>+3 积极</span></div>
<div class="metrics"><div class="metric"><small>真实标注（参考）</small><strong id="target"></strong></div><div class="metric"><small>本片段绝对误差</small><strong id="error"></strong></div><div class="metric"><small>相对完整输入的变化</small><strong id="delta"></strong></div></div>
<div class="notice" id="notice" aria-live="polite"></div>
<div class="weights" id="weights" hidden><h3>当前门控融合权重</h3><div id="weightrows"></div><p class="hint">权重只在可用模态之间归一化；全部缺失时为 0。权重反映融合方式，不代表因果贡献。</p></div>
<div class="reference"><h3>片段文本参考</h3><p id="rawtext"></p><label class="show-reference" id="referenceControl"><input type="checkbox" id="showReference">缺失时仍显示原文参考（不会进入模型）</label></div>
</section>
</div>
<footer><p id="provenance"></p><p>真实标签与原文只用于对照展示，不参与预测。这里展示单个 seed 的预测，实验报告的主要指标汇总了 3 个训练 seed。英文片段来自 CMU-MOSI，固定官方训练 / 验证 / 测试划分。</p></footer>
</main>
<script id="experiment-data" type="application/json">__DATA_JSON__</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("experiment-data").textContent);
const byId=id=>document.getElementById(id), names=["text","audio","vision"], labels=["文本","声音","画面"];
const signed=value=>(value>0?"+":"")+value.toFixed(3);
const modelSelect=byId("model"),sampleSelect=byId("sample");
for(const name of data.models){const option=document.createElement("option");option.value=name;option.textContent=data.modelLabels[name]+" / "+name;modelSelect.appendChild(option)}
modelSelect.value=data.models.includes("gated")?"gated":data.models[0];
data.ids.forEach((id,index)=>{const option=document.createElement("option");option.value=String(index);option.textContent=String(index+1).padStart(3,"0")+" / "+id;sampleSelect.appendChild(option)});
const weightElements=names.map((name,index)=>{const row=document.createElement("div");row.className="weight-row";const label=document.createElement("span");label.textContent=labels[index];const track=document.createElement("div");track.className="weight-track";const fill=document.createElement("div");fill.className="weight-fill";track.appendChild(fill);const value=document.createElement("span");value.className="weight-value";row.append(label,track,value);byId("weightrows").appendChild(row);return{fill,value}});
function render(){
 const name=modelSelect.value,index=Number(sampleSelect.value),mask=names.map(id=>byId(id).checked?"1":"0").join("");
 const score=data.predictions[name][mask][index],target=data.targets[index],complete=data.predictions[name]["111"][index];
 const color=score>.25?"var(--green)":score<-.25?"var(--rust)":"var(--muted)";
 byId("score").textContent=signed(score);byId("score").style.color=color;
 byId("sentiment").textContent=score>.25?"偏积极":score<-.25?"偏消极":"接近中性";byId("sentiment").style.color=color;
 byId("marker").style.left=((score+3)/6*100).toFixed(3)+"%";
 byId("target").textContent=signed(target);byId("error").textContent=Math.abs(score-target).toFixed(3);byId("delta").textContent=signed(score-complete);
 byId("maskline").textContent="可用性掩码 [文本, 声音, 画面] = ["+mask.split("").join(", ")+"]";
 byId("sampleid").textContent="片段 "+(index+1)+" / "+data.n+" · "+data.ids[index];
 byId("runinfo").textContent="seed "+data.seed+" · epoch "+data.selectedEpochs[name];
 const missing=labels.filter((_,i)=>mask[i]==="0"),unimodalIndex=names.indexOf(name);
 let notice=mask==="000"?"所有模态均缺失：输出先验分数，不读取该片段的任何模态特征。":unimodalIndex>=0&&mask[unimodalIndex]==="0"?"该单模态模型依赖的"+labels[unimodalIndex]+"已缺失，当前输出先验分数。":missing.length?"当前屏蔽："+missing.join("、")+"。仅使用仍然可用的特征与显式可用性掩码。":"三个模态均可用。当前分数来自完整输入的实际检查点推理。";
 if(name==="text"||name==="audio"||name==="vision")notice+=" 此模型只使用"+labels[unimodalIndex]+"，其他模态开关不会改变其输入。";
 byId("notice").textContent=notice;
 const hasWeights=Object.prototype.hasOwnProperty.call(data.weights,name);byId("weights").hidden=!hasWeights;
 if(hasWeights){data.weights[name][mask][index].forEach((weight,i)=>{weightElements[i].fill.style.width=(weight*100).toFixed(2)+"%";weightElements[i].value.textContent=(weight*100).toFixed(1)+"%"})}
 const reveal=mask[0]==="1"||byId("showReference").checked;
 byId("rawtext").textContent=reveal?data.texts[index]:"文本模态已缺失，原文参考已隐藏。";
 byId("rawtext").className=reveal?"":"hidden-text";
 byId("referenceControl").style.display=mask[0]==="0"?"flex":"none";
 byId("previous").disabled=index===0;byId("next").disabled=index===data.n-1;
}
[modelSelect,sampleSelect,...names.map(byId),byId("showReference")].forEach(element=>element.addEventListener("change",render));
byId("previous").addEventListener("click",()=>{sampleSelect.value=String(Math.max(0,Number(sampleSelect.value)-1));render()});
byId("next").addEventListener("click",()=>{sampleSelect.value=String(Math.min(data.n-1,Number(sampleSelect.value)+1));render()});
byId("restore").addEventListener("click",()=>{names.forEach(id=>byId(id).checked=true);render()});
byId("provenance").textContent="离线实验演示 · "+data.n+" 个官方测试片段 · "+data.models.length+" 种方法 · 8 种模态组合 · 实际检查点 seed "+data.seed+" · 预测保留 6 位小数";
render();
</script>
</body>
</html>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--run", default="results/mvp")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    build_demo(args.data, args.run, args.seed)


if __name__ == "__main__":
    main()
