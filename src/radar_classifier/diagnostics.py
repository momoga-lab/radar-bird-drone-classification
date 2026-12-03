"""Frozen-weight responses to per-band residual scaling at fixed row means."""

import csv
from collections import defaultdict
from statistics import median

import numpy as np
import torch

from .features import median_center
from .fold_data import LABELS, Standardizer
from .project import ROOT, ModelSpec, load_json, save_json


@torch.inference_mode()
def predict(model, images, batch_size, device):
    logits = torch.cat([model({"image": batch.to(device)}).cpu() for batch in images.split(batch_size)])
    return logits.softmax(1)[:, 1].numpy(), (logits[:, 1] - logits[:, 0]).numpy(), logits.argmax(1).numpy()


def record(sample, cohort, variant, seed, band, factor, original, changed, index):
    before_p, before_margin, before = (column[index].item() for column in original)
    after_p, after_margin, after = (column[index].item() for column in changed)
    correct = LABELS.index(sample.label)
    return {"member": sample.member, "target": sample.target, "condition": sample.condition,
            "label": sample.label, "fold": sample.development_fold, "radar_ghz": sample.band_ghz,
            "cohort": cohort, "model": variant, "seed": seed, "modified_band": band, "factor": factor,
            "p_drone_original": before_p, "p_drone_modified": after_p, "delta_pp": (after_p - before_p) * 100,
            "delta_logit_margin": after_margin - before_margin, "original_prediction": LABELS[before],
            "modified_prediction": LABELS[after], "wrong_to_right": before != correct and after == correct,
            "right_to_wrong": before == correct and after != correct}


def summarize(rows, groups):
    parts = defaultdict(list)
    for row in rows:
        parts[tuple(row[key] for key in groups)].append(row)
    return [{**dict(zip(groups, names)), "spectra": len({r["member"] for r in part}), "trials": len(part),
             "median_delta_pp": median(r["delta_pp"] for r in part),
             "wrong_to_right": sum(r["wrong_to_right"] for r in part),
             "right_to_wrong": sum(r["right_to_wrong"] for r in part)}
            for names, part in sorted(parts.items())]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(output, data, device, settings):
    output.mkdir(parents=True, exist_ok=False)
    cohorts = load_json(ROOT / "data/splits/diagnostic_cohorts.json")
    membership = {member: cohort for cohort, names in cohorts.items() for member in names}
    if len(membership) != 348 or set(membership) != data.members or sum(map(len, cohorts.values())) != 348:
        raise ValueError("Diagnostic cohorts must partition the fixed development split.")
    rows, direction = [], defaultdict(lambda: {"pairs": 0, "strict_probability": 0, "strict_logit_margin": 0})
    max_mean_error = max_std_ratio_error = 0.0
    for fold in data.folds:
        samples, matrices = data.subset(data.folds[fold]["validation"])
        raw = np.stack([median_center(matrix) for matrix in matrices])
        means = raw.mean(axis=2, keepdims=True)
        networks = {}
        for variant in ("a", "b"):
            for seed in settings["seeds"]:
                model, scalers = ModelSpec("compression", variant).frozen(fold, seed, device)
                image_scaler = Standardizer(**scalers["image"])
                original = predict(model, image_scaler.transform(raw[:, None]), settings["batch_size"], device)
                networks[variant, seed] = model, image_scaler, original
        for band in range(1, 17):
            region = slice((band - 1) * 32, band * 32)
            original_std = raw[:, region].mean(axis=1).std(axis=1)
            responses = {}
            for factor in (0.5, 1.5):
                changed = raw.copy()
                changed[:, region] = means[:, region] + factor * (raw[:, region] - means[:, region])
                max_mean_error = max(max_mean_error, float(np.abs(changed.mean(axis=2, keepdims=True) - means).max()))
                new_std = changed[:, region].mean(axis=1).std(axis=1)
                max_std_ratio_error = max(max_std_ratio_error, float(np.abs(new_std / original_std - factor).max()))
                for (variant, seed), (model, scaler, original) in networks.items():
                    modified = predict(model, scaler.transform(changed[:, None]), settings["batch_size"], device)
                    responses[variant, seed, factor] = modified
                    rows.extend(record(sample, membership[sample.member], variant, seed, band, factor,
                                       original, modified, index) for index, sample in enumerate(samples))
            for (variant, seed), (_, _, original) in networks.items():
                small, large = (responses[variant, seed, factor] for factor in (0.5, 1.5))
                probability = (small[0] > original[0]) & (large[0] < original[0])
                margin = (small[1] > original[1]) & (large[1] < original[1])
                for index, sample in enumerate(samples):
                    group = direction[membership[sample.member], sample.label]
                    group["pairs"] += 1
                    group["strict_probability"] += int(probability[index])
                    group["strict_logit_margin"] += int(margin[index])
    write_csv(output / "predictions.csv", rows)
    write_csv(output / "cohort-summary.csv", summarize(rows, ("cohort", "label", "factor")))
    write_csv(output / "target-band-summary.csv",
              summarize(rows, ("cohort", "label", "target", "radar_ghz", "model", "seed", "modified_band", "factor")))
    agreement = [{"cohort": cohort, "label": label, **counts} for (cohort, label), counts in sorted(direction.items())]
    save_json(output / "directions.json", {"groups": agreement, "max_row_mean_error_db": max_mean_error,
                                           "max_changed_band_std_ratio_error": max_std_ratio_error})
    print(f"{sum(row['strict_probability'] for row in agreement):,}/{sum(row['pairs'] for row in agreement):,} "
          "paired perturbations had the strict expected probability direction.")
