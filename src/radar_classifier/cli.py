"""Predict, evaluate frozen weights, and retrain development folds."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from .fold_data import LABELS
from .project import DEFAULT_ARCHIVE, EXPERIMENTS, ROOT, DevelopmentData, ModelSpec, download, load_json, save_json
from .training import evaluate, train_epoch, write_predictions


def predict(args, data, device):
    model, scalers = ModelSpec("demo", args.variant).frozen(None, args.seed, device)
    samples, matrices = data.subset([args.member])
    batch, _ = ModelSpec("demo", args.variant).dataset(samples, matrices, scalers)
    _, probabilities = evaluate(model, DataLoader(batch), device)
    p = probabilities[0]
    print(json.dumps({"member": args.member, "prediction": LABELS[int(p.argmax())],
                      "probabilities": dict(zip(LABELS, map(float, p)))}, ensure_ascii=False, indent=2))


def train(spec, fold, seed, data, device, settings, out):
    (train_samples, train_arrays), (valid_samples, valid_arrays) = data.training_sets(fold)
    training, scalers = spec.dataset(train_samples, train_arrays)
    validation, _ = spec.dataset(valid_samples, valid_arrays, scalers)
    if spec.uses_narrow_std and device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(False)
    torch.manual_seed(seed)
    model = spec.build().to(device)
    optimizer_args = dict(settings["optimizer"])
    optimizer_args["betas"] = tuple(optimizer_args["betas"])
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_args)
    weights = (len(training) / (2 * torch.bincount(training.labels, minlength=2).float())).to(device)
    loader = DataLoader(training, batch_size=settings["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(validation, batch_size=settings["batch_size"])
    train_eval_loader = DataLoader(training, batch_size=settings["batch_size"]) if spec.uses_narrow_std else None
    history = []
    for epoch in range(1, settings["epochs"] + 1):
        loss = train_epoch(model, loader, optimizer, weights, device)
        training_eval = evaluate(model, train_eval_loader, device)[0] if train_eval_loader is not None else None
        score, p = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": loss, **score}
        if training_eval is not None:
            record["training_eval"] = training_eval
        history.append(record)
    save_json(out / "training.json", history)
    save_json(out / "standardizers.json", scalers)
    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, out / "weights.pt")
    return validation, score, p


def evaluate_matrix(args, data, device, settings):
    if args.experiment == "demo":
        raise ValueError("Use predict with a demonstration checkpoint.")
    variants = (args.variant,) if args.variant else EXPERIMENTS[args.experiment]
    if any(v not in EXPERIMENTS[args.experiment] for v in variants):
        raise ValueError(f"Choose one of {EXPERIMENTS[args.experiment]}")
    if args.command == "train" and args.experiment in ("compression", "spread"):
        # The aliases still construct the same architectures and feature modes.
        print("Training the requested architecture and feature setting from initialization.")
    folds = (args.fold,) if args.fold else tuple(data.folds)
    seeds = (args.seed,) if args.seed else tuple(settings["seeds"])
    args.output.mkdir(parents=True, exist_ok=False)
    all_results = []
    for variant in variants:
        spec = ModelSpec(args.experiment, variant)
        for fold in folds:
            for seed in seeds:
                out = args.output / variant / f"fold-{fold}" / f"seed-{seed}"
                out.mkdir(parents=True)
                if args.command == "train":
                    validation, score, p = train(spec, fold, seed, data, device, settings, out)
                else:
                    model, scalers = spec.frozen(fold, seed, device)
                    samples, matrices = data.subset(data.folds[fold]["validation"])
                    validation, _ = spec.dataset(samples, matrices, scalers)
                    score, p = evaluate(model, DataLoader(validation, batch_size=settings["batch_size"]), device)
                write_predictions(out / "predictions.csv", validation, p)
                save_json(out / "metrics.json", score)
                all_results.append({"variant": variant, "fold": fold, "seed": seed, **score})
    summary = []
    for variant in variants:
        scores_by_fold = [[s["macro_f1"] for s in all_results if s["variant"] == variant and s["fold"] == fold]
                          for fold in folds]
        summary.append({"variant": variant, "macro_f1": mean(map(mean, scores_by_fold)),
                        "folds": len(folds), "seeds_per_fold": len(seeds)})
    save_json(args.output / "folds-and-seeds.json", all_results)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(f"{row['variant']:>10}  Macro-F1 {row['macro_f1']:.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("download", "fetch and verify the official MathWorks dataset"),
        ("predict", "classify a development spectrogram"),
        ("evaluate", "reproduce development results with distributed checkpoints"),
        ("train", "fit a fresh model on the selected development split"),
        ("diagnose", "scale temporal variation independently in all 16 bands"),
        ("benchmark", "measure single-image forward and end-to-end latency"),
    ]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
        if command != "download":
            sub.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
        if command == "predict":
            sub.add_argument("--member", required=True)
            sub.add_argument("--variant", default="std", choices=EXPERIMENTS["demo"])
            sub.add_argument("--seed", type=int, default=2026, choices=(2026, 2027, 2028))
        elif command in ("evaluate", "train"):
            sub.add_argument("experiment", choices=tuple(k for k in EXPERIMENTS if k != "demo"))
            sub.add_argument("--variant")
            sub.add_argument("--fold", type=int, choices=range(1, 5))
            sub.add_argument("--seed", type=int, choices=(2026, 2027, 2028))
            sub.add_argument("--output", type=Path, required=True)
        elif command in ("diagnose", "benchmark"):
            sub.add_argument("--output", type=Path, required=True)
        if command == "benchmark":
            sub.set_defaults(device="cuda")
            sub.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.command == "download":
        download(args.archive)
        print(f"Verified official dataset: {args.archive}")
        return
    settings = load_json(ROOT / "configs/training.json")
    if tuple(settings["class_order"]) != LABELS:
        raise ValueError("The checkpoint class order must match the data labels.")
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment. Select --device cpu or install CUDA PyTorch.")
    data = DevelopmentData(args.archive)
    if args.command == "predict":
        predict(args, data, args.device)
    elif args.command in ("evaluate", "train"):
        evaluate_matrix(args, data, args.device, settings)
    elif args.command == "diagnose":
        from .diagnostics import run
        run(args.output, data, args.device, settings)
    else:
        from .benchmark import run
        run(args.output, data, args.device, args.rounds, settings["seeds"])
