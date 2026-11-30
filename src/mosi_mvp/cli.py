from __future__ import annotations

import argparse
import json


def main():
    parser = argparse.ArgumentParser(description="CMU-MOSI missing-modality sentiment MVP")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Pool and train-standardize MMSA features")
    prepare.add_argument("--input", default="data/raw/aligned_50.pkl")
    prepare.add_argument("--output", default="data/processed")
    train = commands.add_parser("train", help="Train, validation-select, and evaluate all baselines")
    train.add_argument("--data", default="data/processed")
    train.add_argument("--output", default="results/mvp")
    train.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    train.add_argument("--models", nargs="+", default=["text", "audio", "vision", "concat", "concat_dropout", "gated_no_dropout", "gated"])
    train.add_argument("--epochs", type=int, default=120)
    train.add_argument("--device", default="cpu")
    report = commands.add_parser("report", help="Regenerate figures and Chinese experiment report")
    report.add_argument("--run", default="results/mvp")
    report.add_argument("--data", default="data/processed")
    predict = commands.add_parser("predict", help="Infer a prepared dataset clip with an availability mask")
    predict.add_argument("--data", default="data/processed")
    predict.add_argument("--checkpoint", default="results/mvp/checkpoints/gated_11.pt")
    predict.add_argument("--split", choices=["train", "valid", "test"], default="test")
    predict.add_argument("--index", type=int, default=0)
    predict.add_argument("--mask", nargs=3, type=int, choices=[0, 1], default=[1, 1, 1], metavar=("TEXT", "AUDIO", "VISION"))
    predict.add_argument("--features", help="External clip .npz with text/audio/vision arrays, pooled or (T,D); skips dataset demo")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_dataset
        print(json.dumps(prepare_dataset(args.input, args.output), indent=2, ensure_ascii=False))
    elif args.command == "train":
        from .train import ExperimentConfig, run_experiment
        run_experiment(args.data, args.output, ExperimentConfig(models=args.models, seeds=args.seeds, max_epochs=args.epochs, device=args.device))
    elif args.command == "report":
        from .report import generate_report
        generate_report(args.run, args.data)
    else:
        from .predict import predict_clip
        print(json.dumps(predict_clip(args.data, args.checkpoint, args.split, args.index, args.mask, args.features), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
