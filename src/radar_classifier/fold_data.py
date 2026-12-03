"""Prepare model inputs and fit scaling using the training side of one fold."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import iter_splits, list_samples, read_spectrogram
from .features import extract_features, extract_temporal_spread, median_center, time_permutation


LABELS = ("bird", "drone")


def development_splits(archive):
    samples = tuple(sample for sample in list_samples(archive) if sample.development_fold is not None)
    for name, train, validation in iter_splits(samples):
        if name.startswith("development_"):
            yield name, train, validation


def smoke_subset(samples, seed, per_class=4):
    generator = np.random.default_rng(seed)
    chosen = []
    for label in LABELS:
        candidates = [sample for sample in samples if sample.label == label]
        positions = generator.choice(len(candidates), min(per_class, len(candidates)), replace=False)
        chosen.extend(candidates[index] for index in positions)
    return tuple(sorted(chosen, key=lambda sample: sample.member))


def read_inputs(archive, samples):
    if any(sample.development_fold is None for sample in samples):
        raise ValueError("The development pipeline requires samples assigned to a development fold.")
    columns = {name: [] for name in (
        "raw", "centered", "shape", "ordered", "shuffled", "spread", "brightness", "background"
    )}
    for sample in samples:
        raw = read_spectrogram(archive, sample)
        centered = median_center(raw)
        shape, variation = extract_features(raw)
        order = time_permutation(raw.shape[1], sample.member)
        _, shuffled_variation = extract_features(raw[:, order])
        lower, median = np.percentile(raw, [10, 50])
        low_mask = centered <= -6.0
        columns["raw"].append(raw[None, :, :])
        columns["centered"].append(centered[None, :, :])
        columns["shape"].append(shape)
        columns["ordered"].append(variation)
        columns["shuffled"].append(shuffled_variation)
        columns["spread"].append(extract_temporal_spread(raw))
        columns["brightness"].append([median])
        columns["background"].append([lower, low_mask.mean(), low_mask.mean(axis=0).std()])
    return {name: np.stack(values) for name, values in columns.items()}


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values, image=False):
        axis = None if image else 0
        mean = np.mean(values, axis=axis)
        std = np.std(values, axis=axis)
        return cls(mean, np.where(std > 1e-12, std, 1.0))

    def transform(self, values):
        return torch.from_numpy(((values - self.mean) / self.scale).astype(np.float32))

    def as_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}


class FoldDataset(Dataset):
    def __init__(self, samples, inputs):
        self.samples = samples
        self.inputs = inputs
        self.labels = torch.tensor([LABELS.index(sample.label) for sample in samples], dtype=torch.long)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return {name: tensor[index] for name, tensor in self.inputs.items()}, self.labels[index]


def prepare_datasets(variant, train_samples, validation_samples, train_values, validation_values):
    selected = {}
    if variant.image:
        selected["image"] = variant.image
    if variant.shape:
        selected["shape"] = "shape"
    if variant.variation:
        selected["variation"] = variant.variation
    if variant.diagnostic:
        selected["diagnostic"] = variant.diagnostic

    train_tensors, validation_tensors, scalers = {}, {}, {}
    for name, source in selected.items():
        scaler = Standardizer.fit(train_values[source], image=name == "image")
        train_tensors[name] = scaler.transform(train_values[source])
        validation_tensors[name] = scaler.transform(validation_values[source])
        scalers[name] = {"source": source, **scaler.as_dict()}
    if variant.fusion_head:
        for name, width in (("shape", 32), ("variation", 16)):
            if name not in train_tensors:
                train_tensors[name] = torch.zeros(len(train_samples), width)
                validation_tensors[name] = torch.zeros(len(validation_samples), width)
    train_data = FoldDataset(train_samples, train_tensors)
    validation_data = FoldDataset(validation_samples, validation_tensors)
    return train_data, validation_data, scalers
