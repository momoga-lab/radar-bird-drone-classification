"""Project configuration, archived checkpoints, and development-only input."""

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch

from .dataset import list_samples, read_spectrogram
from .features import median_center
from .fold_data import FoldDataset, Standardizer
from .model import BasicCNN, KERNELS, NarrowCNN, SpreadCNN, TIME_STRIDES, conv_block, std_from_centered
from .spread import scaled_spread, spread_from_centered


ROOT = Path(__file__).resolve().parents[2]
DATASET_URL = "https://ssd.mathworks.com/supportfiles/radar/data/droneBirdSpectrogramDataset.zip"
DATASET_SHA256 = "b75d0e98296bca73361a3128336b3e6dea45855ced18343416ec99235fc2fa11"
DEFAULT_ARCHIVE = ROOT / "data/raw/droneBirdSpectrogramDataset.zip"
EXPERIMENTS = {
    "kernel": ("3x3", "5x3", "3x5"),
    "time": ("time-10", "time-20", "time-40"),
    "pooling": ("avg", "max", "avgmax"),
    "depth": ("depth-2", "depth-3", "depth-4"),
    "compensation": ("2-off", "2-on", "3-off", "3-on"),
    "spread": ("none", "std", "iqr", "both"),
    "narrow": ("b",),
    "compression": ("a", "b", "c"),
    "demo": ("none", "std", "iqr", "both"),
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path):
    if path.exists():
        if file_hash(path) != DATASET_SHA256:
            raise ValueError(f"Unexpected dataset checksum: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        urllib.request.urlretrieve(DATASET_URL, partial)
        if file_hash(partial) != DATASET_SHA256:
            raise ValueError("The downloaded archive does not match the published experiment dataset.")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


class DevelopmentData:
    def __init__(self, archive_path):
        self.path = archive_path
        self.folds = {fold: load_json(ROOT / f"data/splits/fold-{fold}.json") for fold in range(1, 5)}
        self.members = {name for split in self.folds.values() for name in split["validation"]}
        with ZipFile(self.path) as archive:
            self.samples = {s.member: s for s in list_samples(archive) if s.development_fold is not None}
        if len(self.members) != 348 or self.members != self.samples.keys():
            raise ValueError("The archive and fixed development split disagree.")
        for fold, split in self.folds.items():
            expected = {name for name, sample in self.samples.items() if sample.development_fold == fold}
            if (len(split["validation"]) != len(expected) or set(split["validation"]) != expected
                    or len(split["train"]) != 348 - len(expected) or set(split["train"]) != self.members - expected):
                raise ValueError(f"Invalid membership for development fold {fold}.")
        self.raw = {}

    def subset(self, names):
        if not set(names) <= self.members:
            raise ValueError("Only members listed in the fixed development split can be used.")
        with ZipFile(self.path) as archive:
            for name in names:
                if name not in self.raw:
                    self.raw[name] = read_spectrogram(archive, self.samples[name])
        return [self.samples[name] for name in names], [self.raw[name] for name in names]

    def training_sets(self, fold):
        split = self.folds[fold]
        return self.subset(split["train"]), self.subset(split["validation"])


@dataclass(frozen=True)
class ModelSpec:
    experiment: str
    variant: str

    @property
    def stored(self):
        if self.experiment == "compression":
            return {
                "a": ModelSpec("depth", "depth-3"),
                "b": ModelSpec("narrow", "b"),
                "c": ModelSpec("narrow-std", "c"),
            }[self.variant]
        if self.experiment == "spread" and self.variant in ("none", "both"):
            return ModelSpec("compensation", "3-off" if self.variant == "none" else "3-on")
        return self

    @property
    def uses_narrow_std(self):
        return self.stored.experiment == "narrow-std"

    @property
    def spread_mode(self):
        if self.experiment == "compensation":
            return "both" if self.variant.endswith("-on") else "none"
        if self.experiment in ("spread", "demo"):
            return self.variant
        return None

    def build(self):
        if self.experiment in ("spread", "demo"):
            return SpreadCNN(3)
        if self.experiment == "compensation":
            return SpreadCNN(int(self.variant[0]))
        if self.stored.experiment in ("narrow", "narrow-std"):
            return NarrowCNN(conv_block, enabled_std=self.uses_narrow_std)
        size = KERNELS[self.variant] if self.experiment == "kernel" else KERNELS["3x5"]
        strides = TIME_STRIDES[self.variant.split("-")[-1]] if self.experiment == "time" else (2, 2)
        pooling = self.variant if self.experiment == "pooling" else "avg"
        depth = int(self.variant[-1]) if self.experiment == "depth" else 3
        return BasicCNN(size, time_strides=strides, pooling=pooling, depth=depth)

    def frozen(self, fold, seed, device):
        spec = self.stored
        subset = ROOT / "checkpoints" / spec.experiment
        if spec.experiment != "demo":
            subset /= f"fold-{fold}"
        weights = subset / f"seed-{seed}" / f"{spec.variant}.pt"
        integrity = load_json(ROOT / "checkpoints/sha256.json")
        if file_hash(weights) != integrity[weights.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Checkpoint checksum mismatch: {weights}")
        net = self.build()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        return net.to(device).eval(), load_json(subset / "standardizers.json")

    def dataset(self, samples, matrices, scalers=None):
        centered = [median_center(x) for x in matrices]
        images = np.stack([x[None] for x in centered])
        mode = self.spread_mode
        narrow_std = np.stack([std_from_centered(x) for x in centered]) if self.uses_narrow_std else None
        if scalers is None:
            scalers = {"image": Standardizer.fit(images, image=True).as_dict()}
            if narrow_std is not None:
                scalers["std"] = Standardizer.fit(narrow_std).as_dict()
            elif mode is not None:
                full_spread = np.stack([spread_from_centered(x) for x in centered])
                scalers["spread"] = Standardizer.fit(full_spread).as_dict()
        inputs = {"image": Standardizer(**scalers["image"]).transform(images)}
        if narrow_std is not None:
            inputs["std"] = Standardizer(**scalers["std"]).transform(narrow_std)
        elif mode == "none":
            inputs["spread"] = torch.zeros((len(samples), 32))
        elif mode is not None:
            spread = np.stack([spread_from_centered(x, mode) for x in centered])
            inputs["spread"] = scaled_spread(Standardizer(**scalers["spread"]), spread, mode)
        return FoldDataset(samples, inputs), scalers
