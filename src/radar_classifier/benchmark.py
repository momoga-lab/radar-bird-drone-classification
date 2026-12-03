"""Batch-one resource measurements with real feature extraction and transfer."""

from itertools import permutations
from time import perf_counter_ns

import numpy as np
import torch

from .diagnostics import write_csv
from .features import median_center
from .fold_data import Standardizer
from .model import NarrowCNN, conv_block, std_from_centered
from .project import ROOT, ModelSpec, load_json, save_json


def prepare(raw, scales, include_std):
    centered = median_center(raw)
    inputs = {"image": scales[0].transform(centered[None, None])}
    if include_std:
        inputs["std"] = scales[1].transform(std_from_centered(centered)[None])
    return inputs


def transfer(inputs, device, packed):
    if not packed:
        return {key: tensor.to(device) for key, tensor in inputs.items()}
    image, std = inputs["image"], inputs["std"]
    flat = np.empty(image.numel() + std.numel(), dtype=np.float32)
    flat[:image.numel()] = image.numpy().ravel(order="K")
    flat[image.numel():] = std.numpy().ravel()
    joined = torch.from_numpy(flat).to(device)
    return {"image": joined.as_strided(image.shape, image.stride()),
            "std": joined.narrow(0, image.numel(), std.numel()).view(std.shape)}


@torch.inference_mode()
def run(output, data, device, rounds):
    if rounds < 1:
        raise ValueError("Select at least one round.")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2026)
    paths = ("a", "b", "c", "c-packed")
    narrow = NarrowCNN(conv_block, False).to(device).eval()
    fused = NarrowCNN(conv_block, True).to(device).eval()
    missing, unexpected = fused.load_state_dict(narrow.state_dict(), strict=False)
    if set(missing) != {"std_projection.weight", "std_head.weight"} or unexpected:
        raise ValueError("The initialized image branches must match.")
    specs = {}
    inputs = {}
    for fold in data.folds:
        a, image = ModelSpec("compression", "a").frozen(fold, 2026, device)
        full = load_json(ROOT / f"checkpoints/spread/fold-{fold}/standardizers.json")["spread"]
        scales = (Standardizer(**image["image"]),
                  Standardizer(np.array(full["mean"][:16]), np.array(full["scale"][:16])))
        specs[fold] = ({"a": a, "b": narrow, "c": fused, "c-packed": fused}, scales)
        samples, raw = data.subset(data.folds[fold]["validation"])
        for sample, matrix in zip(samples, raw):
            image_only = transfer(prepare(matrix, scales, False), device, False)
            with_spread = transfer(prepare(matrix, scales, True), device, False)
            inputs[sample.member] = (fold, matrix, image_only, with_spread)
    if device == "cuda":
        sync = torch.cuda.synchronize
    else:
        def sync(): pass

    def call(name, member, scope):
        fold, raw, image, spread = inputs[member]
        models, scales = specs[fold]
        with_std = name.startswith("c")
        if scope == "forward":
            returned = models[name](spread if with_std else image)
            sync()
            return returned
        batch = transfer(prepare(raw, scales, with_std), device, name == "c-packed")
        return int(models[name](batch).argmax(1).item())

    order = list(permutations(paths))
    generator = np.random.default_rng(2026)
    rows = []
    members = sorted(inputs)
    for scope in ("forward", "end_to_end"):
        for round_id in range(1, rounds + 1):
            shuffled = generator.permutation(members)
            for member in shuffled[:24]:
                for name in paths:
                    call(name, member, scope)
            for index, member in enumerate(shuffled):
                for name in order[(index + round_id) % len(order)]:
                    sync()
                    start = perf_counter_ns()
                    call(name, member, scope)
                    rows.append({"scope": scope, "round": round_id, "member": member, "path": name,
                                 "milliseconds": (perf_counter_ns() - start) / 1e6})
    write_csv(output / "timings.csv", rows)
    summary = []
    for scope in ("forward", "end_to_end"):
        for name in paths:
            duration = [row["milliseconds"] for row in rows if row["scope"] == scope and row["path"] == name]
            peak = None
            if device == "cuda":
                # All models and prepared inputs stay resident. Report the increase above that baseline.
                baseline = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                for member in members[:24]:
                    call(name, member, scope)
                sync()
                peak = torch.cuda.max_memory_allocated() - baseline
            summary.append({"scope": scope, "path": name, "p50_ms": float(np.median(duration)),
                            "p90_ms": float(np.quantile(duration, .9)), "cuda_peak_increase_bytes": peak})
    write_csv(output / "summary.csv", summary)
    save_json(output / "settings.json", {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                                       "rounds": rounds, "batch_size": 1, "torch": torch.__version__})
    print(f"Measured {len(rows):,} calls. See {output / 'summary.csv'}")
