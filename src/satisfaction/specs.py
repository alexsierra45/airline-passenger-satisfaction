"""Declarative description of an experiment.

An :class:`ExperimentSpec` holds everything needed to reproduce a run
(``model`` + ``train`` + ``seeds``) together with the reasoning that motivated
it (``diagnosis`` -> ``hypothesis`` -> ``change``). Only the reproducibility
part enters the configuration hash; the narrative can be revised without
retraining, and every revision is kept in the registry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Literal

# The phase states WHICH PROBLEM an experiment attacks (lecture 2.1 flowchart), not which
# technique it uses: optimizers, normalization, architecture... are tools inside it.
Phase = Literal["baseline", "preprocessing", "bias", "variance", "diagnostic", "selection"]
PHASES: tuple[str, ...] = ("baseline", "preprocessing", "bias", "variance", "diagnostic", "selection")


def _sci(value: float) -> str:
    """Compact number: 0.0001 -> '1e-4', 0.0005 -> '5e-4', 0.2 -> '0.2'."""
    if value >= 0.01:
        return f"{value:g}"
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


# Fields added after the first experiments were registered. They are left out
# of the configuration hash while they hold their default value, so the hashes
# (and caches) of earlier experiments stay valid.
_ADDED_MODEL_FIELDS = {"input_normalization": "none"}
_ADDED_TRAIN_FIELDS = {"lr_decay_rate": None, "weight_decay": 0.0}


def _strip_added(d: dict[str, Any], added: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not (k in added and v == added[k])}


def variant(spec: "ExperimentSpec", default_epochs: int = 100) -> str:
    """Regularisation and non-default training settings, for compact tables."""
    parts = []
    if spec.model.input_normalization != "none":
        parts.append("ent. estand.")
    if spec.model.regularization() != "-":
        parts.append(spec.model.regularization())
    if spec.train.optimizer != "adam" or spec.train.learning_rate != 1e-3:
        parts.append(f"{spec.train.optimizer} lr={_sci(spec.train.learning_rate)}")
    if spec.train.weight_decay:
        parts.append(f"WD={_sci(spec.train.weight_decay)}")
    if spec.train.lr_decay_rate is not None:
        parts.append(f"lr×{spec.train.lr_decay_rate:g}/ép")
    if spec.train.early_stopping_patience is not None:
        parts.append(f"ES(p={spec.train.early_stopping_patience})")
    if spec.train.epochs != default_epochs:
        parts.append(f"{spec.train.epochs} ép.")
    if spec.train.train_fraction < 1.0:
        parts.append(f"train {spec.train.train_fraction:.0%}")
    return ", ".join(parts) if parts else "-"


@dataclass(frozen=True)
class ModelConfig:
    """Architecture of a fully connected binary classifier."""

    hidden_units: tuple[int, ...] = (16,)
    activation: str = "relu"
    initializer: str = "he_normal"
    batch_norm: bool = False
    dropout: float = 0.0
    l2: float = 0.0
    input_normalization: str = "none"  # "none" | "standardize" (mu, sigma from train only)

    def __post_init__(self) -> None:
        object.__setattr__(self, "hidden_units", tuple(int(u) for u in self.hidden_units))

    def architecture(self) -> str:
        """Short architecture label, e.g. ``27-[64,32]-1``."""
        hidden = ",".join(str(u) for u in self.hidden_units)
        return f"[{hidden}]" if hidden else "[] (logística)"

    def regularization(self) -> str:
        parts = []
        if self.batch_norm:
            parts.append("BN")
        if self.dropout:
            parts.append(f"DO={self.dropout:g}")
        if self.l2:
            parts.append(f"L2={_sci(self.l2)}")
        return ", ".join(parts) if parts else "-"


@dataclass(frozen=True)
class TrainConfig:
    """Optimisation hyper-parameters."""

    optimizer: str = "adam"
    learning_rate: float = 1e-3
    batch_size: int = 64
    epochs: int = 100
    early_stopping_patience: int | None = None
    train_fraction: float = 1.0  # < 1 only for learning-curve diagnostics
    lr_decay_rate: float | None = None  # exponential decay applied once per epoch (staircase)
    weight_decay: float = 0.0  # decoupled weight decay, only for optimizer="adamw"

    def describe(self) -> str:
        parts = [f"{self.optimizer} lr={_sci(self.learning_rate)}", f"bs={self.batch_size}", f"ép={self.epochs}"]
        if self.weight_decay:
            parts.append(f"WD={_sci(self.weight_decay)}")
        if self.lr_decay_rate is not None:
            parts.append(f"lr×{self.lr_decay_rate:g}/ép")
        if self.early_stopping_patience is not None:
            parts.append(f"ES(p={self.early_stopping_patience})")
        if self.train_fraction < 1.0:
            parts.append(f"train={self.train_fraction:.0%}")
        return ", ".join(parts)


@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    name: str
    cycle: int
    phase: Phase
    parent: str | None
    diagnosis: str
    hypothesis: str
    change: str
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {self.phase!r}")
        object.__setattr__(self, "seeds", tuple(int(s) for s in self.seeds))

    # -- serialisation ----------------------------------------------------
    def config_dict(self) -> dict[str, Any]:
        """Training-relevant configuration (enters the hash)."""
        return {
            "model": _strip_added(asdict(self.model), _ADDED_MODEL_FIELDS),
            "train": _strip_added(asdict(self.train), _ADDED_TRAIN_FIELDS),
            "seeds": list(self.seeds),
        }

    def narrative_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "hypothesis": self.hypothesis,
            "change": self.change,
        }

    def identity_dict(self) -> dict[str, Any]:
        return {
            "exp_id": self.exp_id,
            "name": self.name,
            "cycle": self.cycle,
            "phase": self.phase,
            "parent": self.parent,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.identity_dict(), **self.narrative_dict(), **self.config_dict()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ExperimentSpec":
        model = ModelConfig(**d["model"])
        train = TrainConfig(**d["train"])
        keys = {f.name for f in fields(cls)} - {"model", "train", "seeds"}
        return cls(**{k: d[k] for k in keys}, model=model, train=train, seeds=tuple(d["seeds"]))

    def config_hash(self, *fingerprints: str) -> str:
        payload = json.dumps({"config": self.config_dict(), "data": list(fingerprints)}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def label(self) -> str:
        norm = " | entrada estandarizada" if self.model.input_normalization != "none" else ""
        return f"{self.model.architecture()}{norm} | {self.model.regularization()} | {self.train.describe()}"


def config_diff(parent: ExperimentSpec | None, child: ExperimentSpec) -> list[dict[str, Any]]:
    """List the configuration fields that differ between parent and child."""
    if parent is None:
        return []
    diffs = []
    for section in ("model", "train"):
        p, c = asdict(getattr(parent, section)), asdict(getattr(child, section))
        for key in c:
            if p.get(key) != c[key]:
                diffs.append({"field": f"{section}.{key}", "from": p.get(key), "to": c[key]})
    # Seeds are a measurement choice, not a model change, but still recorded.
    if parent.seeds != child.seeds:
        diffs.append({"field": "seeds", "from": list(parent.seeds), "to": list(child.seeds)})
    return diffs
