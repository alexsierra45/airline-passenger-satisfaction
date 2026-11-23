"""Loading, integrity checks and partitioning of the prepared dataset.

The prepared CSVs are produced by the professor's notebook
(``notebooks/01_PreparingSatisfactionDataset.ipynb``). That notebook shuffles
without a seed, so re-running it changes the row order and therefore the
partitions. To keep every experiment comparable the CSVs are frozen: their
SHA-256 hashes are stored in ``data/processed/checksums.json`` and the split
indices in ``data/splits/splits.json``. Any mismatch aborts with an explicit
error instead of silently producing different partitions.

Access policy: ``load_dev_splits`` only exposes train and dev. The final test
set is reachable exclusively through ``load_test_split``, which records every
access in the experiment registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .tracking import Registry, default_registry


class DataIntegrityError(RuntimeError):
    """Prepared data or partitions differ from the frozen version."""


class HoldoutAlreadyUsedError(RuntimeError):
    """The final test set has already been used for evaluation."""


# -- checksums -----------------------------------------------------------------

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current_checksums() -> dict[str, str]:
    return {p.name: sha256_file(p) for p in (config.ATTRIBUTES_FILE, config.CLASSES_FILE)}


def fingerprint(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def freeze_checksums(overwrite: bool = False) -> dict[str, str]:
    """Store the hashes of the prepared CSVs (done once, after notebook 01)."""
    checksums = current_checksums()
    if config.CHECKSUMS_FILE.exists() and not overwrite:
        frozen = json.loads(config.CHECKSUMS_FILE.read_text())["files"]
        if frozen != checksums:
            raise DataIntegrityError(
                "Los CSV preparados no coinciden con los congelados. Si se ha re-ejecutado el notebook 01 "
                "a propósito, usa overwrite=True y borra data/splits/splits.json: TODOS los experimentos "
                "previos dejarán de ser comparables."
            )
        return checksums
    config.CHECKSUMS_FILE.write_text(
        json.dumps(
            {
                "source": str(config.PREPARATION_NOTEBOOK.relative_to(config.PROJECT_ROOT)),
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": checksums,
            },
            indent=2,
        )
        + "\n"
    )
    return checksums


def verify_checksums() -> str:
    """Abort if the prepared CSVs changed; return the data fingerprint."""
    if not config.CHECKSUMS_FILE.exists():
        raise DataIntegrityError("Falta data/processed/checksums.json: ejecuta `make data` primero.")
    frozen = json.loads(config.CHECKSUMS_FILE.read_text())["files"]
    current = current_checksums()
    if frozen != current:
        changed = [k for k in frozen if frozen[k] != current.get(k)]
        raise DataIntegrityError(
            f"Los ficheros {changed} han cambiado respecto a la versión congelada. Probablemente se re-ejecutó "
            "el notebook 01 (baraja sin semilla). Restaura los CSV con `git checkout data/processed`."
        )
    return fingerprint(frozen)


# -- loading -------------------------------------------------------------------

def load_prepared_data(verify: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    if verify:
        verify_checksums()
    x = pd.read_csv(config.ATTRIBUTES_FILE)
    t = pd.read_csv(config.CLASSES_FILE)[config.TARGET_COLUMN]
    if len(x) != len(t):
        raise DataIntegrityError(f"Attributes ({len(x)}) and classes ({len(t)}) differ in length")
    return x, t


# -- partitions -------------------------------------------------------------------

def _make_split_indices(t: pd.Series, seed: int) -> dict[str, list[int]]:
    """Stratified 80/10/10 split in two cuts (train | rest -> dev | test)."""
    idx = np.arange(len(t))
    holdout = config.DEV_FRACTION + config.TEST_FRACTION
    train_idx, rest_idx = train_test_split(idx, test_size=holdout, random_state=seed, stratify=t.values)
    dev_idx, test_idx = train_test_split(
        rest_idx,
        test_size=config.TEST_FRACTION / holdout,
        random_state=seed,
        stratify=t.values[rest_idx],
    )
    return {name: sorted(int(i) for i in part) for name, part in
            (("train", train_idx), ("dev", dev_idx), ("test", test_idx))}


def make_or_load_splits() -> dict:
    """Return the frozen partition, creating it the first time."""
    data_fp = verify_checksums()
    if config.SPLITS_FILE.exists():
        splits = json.loads(config.SPLITS_FILE.read_text())
        if splits["data_fingerprint"] != data_fp:
            raise DataIntegrityError("splits.json se creó con otros datos preparados.")
        return splits
    _, t = load_prepared_data(verify=False)
    indices = _make_split_indices(t, config.SPLIT_SEED)
    splits = {
        "seed": config.SPLIT_SEED,
        "fractions": {"train": config.TRAIN_FRACTION, "dev": config.DEV_FRACTION, "test": config.TEST_FRACTION},
        "data_fingerprint": data_fp,
        "sizes": {k: len(v) for k, v in indices.items()},
        "indices": indices,
    }
    config.SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.SPLITS_FILE.write_text(json.dumps(splits) + "\n")
    return splits


@dataclass(frozen=True)
class DataSplit:
    name: str
    x: np.ndarray
    t: np.ndarray
    index: np.ndarray  # row numbers in the prepared CSVs

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def positive_rate(self) -> float:
        return float(self.t.mean())


@dataclass(frozen=True)
class DevData:
    """Everything the design process is allowed to see: train and dev only."""

    train: DataSplit
    dev: DataSplit
    feature_names: list[str]
    data_fingerprint: str
    splits_fingerprint: str

    @property
    def input_dim(self) -> int:
        return self.train.x.shape[1]


def _take(name: str, x: pd.DataFrame, t: pd.Series, idx: list[int]) -> DataSplit:
    idx_arr = np.asarray(idx)
    return DataSplit(
        name=name,
        x=x.values[idx_arr].astype("float32"),
        t=t.values[idx_arr].astype("float32"),
        index=idx_arr,
    )


def load_dev_splits() -> DevData:
    splits = make_or_load_splits()
    x, t = load_prepared_data(verify=False)  # verified inside make_or_load_splits
    return DevData(
        train=_take("train", x, t, splits["indices"]["train"]),
        dev=_take("dev", x, t, splits["indices"]["dev"]),
        feature_names=list(x.columns),
        data_fingerprint=splits["data_fingerprint"],
        splits_fingerprint=fingerprint(splits["indices"]),
    )


def subsample(split: DataSplit, fraction: float, seed: int = config.SPLIT_SEED) -> DataSplit:
    """Stratified subsample of a split (learning-curve diagnostics)."""
    if fraction >= 1.0:
        return split
    keep, _ = train_test_split(
        np.arange(split.n), train_size=fraction, random_state=seed, stratify=split.t
    )
    keep = np.sort(keep)
    return DataSplit(split.name, split.x[keep], split.t[keep], split.index[keep])


def load_test_split(reason: str, allow_repeat: bool = False, registry: Registry | None = None) -> DataSplit:
    """Single, logged entry point to the final test set."""
    registry = registry or default_registry()
    previous = registry.events("test_access")
    if previous and not allow_repeat:
        last = previous[-1]
        raise HoldoutAlreadyUsedError(
            f"El conjunto de test ya se usó el {last['timestamp']} ({last['reason']}). Una segunda evaluación "
            "invalida la estimación imparcial; si es imprescindible, usa allow_repeat=True (quedará registrado)."
        )
    splits = make_or_load_splits()
    x, t = load_prepared_data(verify=False)
    registry.append("test_access", {"reason": reason, "repeat": bool(previous), "n": len(splits["indices"]["test"])})
    return _take("test", x, t, splits["indices"]["test"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze prepared data and create the train/dev/test partition")
    parser.add_argument("command", choices=["freeze", "verify"])
    args = parser.parse_args()
    if args.command == "freeze":
        freeze_checksums()
    splits = make_or_load_splits()
    print(f"Datos verificados. Particiones: {splits['sizes']} (semilla {splits['seed']})")


if __name__ == "__main__":
    main()
