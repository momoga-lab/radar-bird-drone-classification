"""Metrics, training, and evaluation shared by the experiments."""

import csv
import numpy as np
import torch
from torch.nn import functional as F
from .fold_data import LABELS

def classification_metrics(labels, predictions):
    counts = np.bincount(2 * labels + predictions, minlength=4).reshape(2, 2)
    total = counts.sum(axis=1)
    predicted = counts.sum(axis=0)
    true_positives = np.diag(counts)
    recall = true_positives / np.maximum(total, 1)
    f1 = 2 * true_positives / np.maximum(total + predicted, 1)
    return {
        "macro_f1": float(f1.mean()),
        "accuracy": float(true_positives.sum() / counts.sum()),
        "recall": dict(zip(LABELS, recall.tolist())),
        "support": dict(zip(LABELS, total.tolist())),
        "confusion_matrix": counts.tolist(),
    }


def move_inputs(inputs, device):
    return {name: tensor.to(device) for name, tensor in inputs.items()}


def train_epoch(model, batches, optimizer, weights, device):
    model.train()
    numerator, denominator = 0.0, 0.0
    for inputs, labels in batches:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(move_inputs(inputs, device))
        weighted_sum = F.cross_entropy(logits, labels, weight=weights, reduction="sum")
        weight_total = weights[labels].sum()
        loss = weighted_sum / weight_total
        if not torch.isfinite(loss):
            raise FloatingPointError("Training loss must be finite.")
        loss.backward()
        optimizer.step()
        numerator += weighted_sum.item()
        denominator += weight_total.item()
    return numerator / denominator


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    scores, labels, loss = [], [], 0.0
    for inputs, batch_labels in batches:
        logits = model(move_inputs(inputs, device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Validation logits must be finite.")
        loss += F.cross_entropy(logits, batch_labels.to(device), reduction="sum").item()
        scores.append(logits.softmax(dim=1).cpu())
        labels.append(batch_labels)
    probabilities = torch.cat(scores).numpy()
    truth = torch.cat(labels).numpy()
    predictions = probabilities.argmax(axis=1)
    metrics = classification_metrics(truth, predictions)
    metrics["loss"] = loss / len(truth)
    return metrics, probabilities


def write_predictions(path, dataset, probabilities):
    rows = []
    for sample, probs in zip(dataset.samples, probabilities, strict=True):
        rows.append({
            "member": sample.member,
            "target": sample.target,
            "band_ghz": sample.band_ghz,
            "label": sample.label,
            "prediction": LABELS[int(probs.argmax())],
            "p_bird": float(probs[0]),
            "p_drone": float(probs[1]),
        })
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
