"""Batch-one resource measurements with the shipped A/B/C checkpoints."""

from itertools import cycle, islice
from time import perf_counter_ns

import numpy as np
import torch

from .diagnostics import write_csv
from .features import median_center
from .fold_data import Standardizer
from .model import std_from_centered
from .project import ModelSpec, save_json


PATHS = ("a", "b", "c", "c-packed")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
SCOPES = ("forward", "end_to_end")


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


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def release(models, device):
    for model in models:
        model.cpu()
    if device == "cuda":
        torch.cuda.synchronize()
        clear_workspace = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear_workspace is not None:
            clear_workspace()
        torch.cuda.empty_cache()


def batch(raw, scales, path, device):
    return transfer(prepare(raw, scales, path.startswith("c")), device, path == "c-packed")


def end_to_end(model, raw, scales, path, device):
    return int(model(batch(raw, scales, path, device)).argmax(1).item())


def load_fold_models(data, seeds):
    models, scalers, samples = {}, {}, {}
    for fold, split in data.folds.items():
        members, arrays = data.subset(split["validation"])
        samples.update({member.member: (fold, array) for member, array in zip(members, arrays, strict=True)})
        for seed in seeds:
            fold_scalers = {}
            for variant in ("a", "b", "c"):
                models[seed, fold, variant], fold_scalers[variant] = ModelSpec("compression", variant).frozen(fold, seed, "cpu")
            if not (fold_scalers["a"]["image"] == fold_scalers["b"]["image"] == fold_scalers["c"]["image"]):
                raise ValueError("A/B/C checkpoints do not share the same fold image standardization.")
            c_scales = fold_scalers["c"]
            scalers[fold] = Standardizer(**c_scales["image"]), Standardizer(**c_scales["std"])
    return models, scalers, samples


def verify_transfers(models, scales, samples, seeds, device):
    checked = 0
    for seed in seeds:
        for fold in scales:
            model = models[seed, fold, "c"].to(device)
            for group, raw in samples.values():
                if group != fold:
                    continue
                cpu = prepare(raw, scales[fold], True)
                separate, packed = transfer(cpu, device, False), transfer(cpu, device, True)
                for key in separate:
                    if (separate[key].stride() != packed[key].stride()
                            or not torch.equal(separate[key].contiguous().view(torch.int32),
                                               packed[key].contiguous().view(torch.int32))):
                        raise ValueError("C packed inputs differ from separately uploaded inputs.")
                if not torch.equal(model(separate).view(torch.int32), model(packed).view(torch.int32)):
                    raise ValueError("C packed logits differ from separately uploaded logits.")
                checked += 1
            del separate, packed
            release((model,), device)
    return checked


def measure_latency(models, scales, samples, rounds, device):
    generator = np.random.default_rng(20261203)
    records = []
    for round_id, seed in enumerate(rounds, 1):
        active = {(fold, variant): models[seed, fold, variant].to(device)
                  for fold in scales for variant in ("a", "b", "c")}
        shuffled = list(generator.permutation(sorted(samples)))
        warmup = [member for fold in scales for member in [m for m in shuffled if samples[m][0] == fold][:6]]
        for scope in SCOPES:
            for index, member in enumerate(warmup + shuffled):
                fold, raw = samples[member]
                order = ORDERS[(index + round_id - 1) % len(ORDERS)]
                for path_index in order:
                    path = PATHS[path_index]
                    model = active[fold, "c" if path == "c-packed" else path]
                    if scope == "forward":
                        prepared = batch(raw, scales[fold], path, device)
                        sync(device)
                        start = perf_counter_ns()
                        result = model(prepared)
                        sync(device)
                        elapsed = perf_counter_ns() - start
                        del result, prepared
                    else:
                        sync(device)
                        start = perf_counter_ns()
                        end_to_end(model, raw, scales[fold], path, device)
                        elapsed = perf_counter_ns() - start
                    if index >= len(warmup):
                        records.append({"scope": scope, "round": round_id, "seed": seed, "member": member,
                                        "path": path, "milliseconds": elapsed / 1e6})
        release(active.values(), device)
    return records


def measure_memory(models, scales, samples, seeds):
    records = []
    device = "cuda"
    for path in PATHS:
        for seed in seeds:
            for fold in scales:
                model = models[seed, fold, "c" if path == "c-packed" else path].to(device)
                fold_samples = [(member, raw) for member, (group, raw) in samples.items() if group == fold]
                for _, raw in fold_samples[:6]:
                    end_to_end(model, raw, scales[fold], path, device)
                for scope in SCOPES:
                    for member, raw in fold_samples:
                        if scope == "forward":
                            prepared = batch(raw, scales[fold], path, device)
                        sync(device)
                        baseline = torch.cuda.memory_allocated()
                        torch.cuda.reset_peak_memory_stats()
                        if scope == "forward":
                            result = model(prepared)
                            sync(device)
                        else:
                            end_to_end(model, raw, scales[fold], path, device)
                        peak = torch.cuda.max_memory_allocated()
                        records.append({"scope": scope, "seed": seed, "member": member, "path": path,
                                        "cuda_peak_allocated_bytes": peak, "cuda_peak_increase_bytes": peak - baseline})
                        if scope == "forward":
                            del result, prepared
                release((model,), device)
    return records


@torch.inference_mode()
def run(output, data, device, rounds, seeds):
    if rounds < 1:
        raise ValueError("Select at least one round.")
    output.mkdir(parents=True, exist_ok=False)
    round_seeds = list(islice(cycle([*seeds, *reversed(seeds)]), rounds))
    used_seeds = sorted(set(round_seeds))
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    models, scales, samples = load_fold_models(data, used_seeds)
    verified = verify_transfers(models, scales, samples, used_seeds, device)
    timings = measure_latency(models, scales, samples, round_seeds, device)
    write_csv(output / "timings.csv", timings)
    memory = measure_memory(models, scales, samples, used_seeds) if device == "cuda" else []
    if memory:
        write_csv(output / "memory.csv", memory)
    summary = []
    for scope in SCOPES:
        for path in PATHS:
            durations = [row["milliseconds"] for row in timings if (row["scope"], row["path"]) == (scope, path)]
            mem = [row for row in memory if (row["scope"], row["path"]) == (scope, path)]
            summary.append({"scope": scope, "path": path, "calls": len(durations), "p50_ms": float(np.median(durations)),
                            "p90_ms": float(np.quantile(durations, .9)),
                            "cuda_peak_allocated_bytes": max((row["cuda_peak_allocated_bytes"] for row in mem), default=None),
                            "cuda_peak_increase_bytes": max((row["cuda_peak_increase_bytes"] for row in mem), default=None)})
    write_csv(output / "summary.csv", summary)
    save_json(output / "settings.json", {"device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
                                       "rounds": rounds, "round_seeds": round_seeds, "batch_size": 1, "torch": torch.__version__,
                                       "checkpoints": "fold-specific trained A/B/C", "verified_c_image_seed_pairs": verified})
    print(f"Measured {len(timings):,} calls with trained checkpoints; verified {verified:,} C image/seed pairs. "
          f"See {output / 'summary.csv'}")
