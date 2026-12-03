"""Read the original MathWorks spectrograms and define fixed group splits."""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath

import numpy as np
from scipy.io import loadmat


MATRIX_SHAPE = (512, 80)
DEVELOPMENT_GROUPS = (
    frozenset({"DJI_Matrice_210", "Bald_Eagle"}),
    frozenset({"DJI_Mavic_3", "Caracara", "Kestrel"}),
    frozenset({"DJI_Mini_2", "Red_Back"}),
    frozenset({"Yuneec_H520E", "Tawny_Owl"}),
)
FINAL_TEST_GROUPS = frozenset({"Autel_Evo_II", "Harris_Hawk"})
TARGET_FOLDS = {
    target: fold for fold, group in enumerate(DEVELOPMENT_GROUPS, start=1) for target in group
}
FILENAME = re.compile(r"(?P<prefix>[A-Za-z0-9_]+)__(?P<index>[0-9]+)_(?P<band>24|94)GHz[.]mat")


@dataclass(frozen=True)
class Sample:
    member: str
    label: str
    target: str
    condition: str
    band_ghz: int
    pair_id: str
    development_fold: int | None

    @property
    def partition(self):
        return "final_test" if self.development_fold is None else "development"


def list_samples(archive):
    members = [name for name in archive.namelist() if name.lower().endswith(".mat")]
    if not members or len(members) != len(set(members)):
        raise ValueError("The dataset must contain uniquely named .mat files.")

    samples = []
    for name in sorted(members):
        path = PurePosixPath(name)
        match = FILENAME.fullmatch(path.name)
        if len(path.parts) != 2 or path.parent.name not in {"bird", "drone"} or match is None:
            raise ValueError(f"Unexpected spectrogram path: {name}")
        label = path.parent.name
        prefix = match["prefix"]
        target, condition = prefix, ""
        if label == "drone":
            target, _, condition = prefix.rpartition("_")
            if condition not in {"hover", "rotate"}:
                raise ValueError(f"Unrecognized drone condition: {name}")
        if target not in TARGET_FOLDS and target not in FINAL_TEST_GROUPS:
            raise ValueError(f"Target has no assigned split: {name}")
        # Same prefix and sample number across the two bands. This is a filename key,
        # not an identifier for the complete raw recording.
        pair_id = f"{label}/{prefix}__{int(match['index'])}"
        samples.append(Sample(name, label, target, condition, int(match["band"]),
                              pair_id, TARGET_FOLDS.get(target)))
    return tuple(samples)


def read_spectrogram(archive, sample):
    with archive.open(sample.member) as source:
        matrix = loadmat(BytesIO(source.read()), variable_names=("matOut",)).get("matOut")
    if matrix is None or matrix.shape != MATRIX_SHAPE or not np.issubdtype(matrix.dtype, np.floating):
        raise ValueError(f"Expected a real floating-point {MATRIX_SHAPE} matOut in {sample.member}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite values in {sample.member}")
    return matrix.astype(np.float64, copy=False)


def iter_splits(samples):
    development = tuple(sample for sample in samples if sample.development_fold is not None)
    final_test = tuple(sample for sample in samples if sample.development_fold is None)
    for fold in range(1, len(DEVELOPMENT_GROUPS) + 1):
        train = tuple(sample for sample in development if sample.development_fold != fold)
        validation = tuple(sample for sample in development if sample.development_fold == fold)
        yield f"development_{fold}", train, validation
    yield "final", development, final_test
