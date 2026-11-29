"""Multi-seed training with immutable, cached and registered runs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from . import config
from .data import DevData, subsample
from .diagnostics import Diagnosis, diagnose_summary
from .models import build_mlp
from .specs import ExperimentSpec, config_diff
from .tracking import Registry, default_registry, show_markdown


class ExperimentConflictError(RuntimeError):
    """An experiment ID was reused with a different configuration."""


_DETERMINISM_ENABLED = False


def configure_determinism() -> None:
    global _DETERMINISM_ENABLED
    if not _DETERMINISM_ENABLED:
        tf.config.experimental.enable_op_determinism()
        _DETERMINISM_ENABLED = True


METRIC_KEYS = ("train_error", "dev_error", "avoidable_bias", "variance",
               "train_loss", "dev_loss", "epochs_run", "best_epoch")


@dataclass
class ExperimentResult:
    spec: ExperimentSpec
    summary: dict[str, Any]
    per_seed: list[dict[str, Any]]
    histories: list[pd.DataFrame]
    run_dir: Path
    cached: bool

    def dev_probabilities(self) -> np.ndarray | None:
        """Seeds x dev-examples matrix of predicted P(satisfied), if saved."""
        files = [self.run_dir / f"dev_proba_seed{r['seed']}.npy" for r in self.per_seed]
        if not all(f.exists() for f in files):
            return None
        return np.stack([np.load(f) for f in files])

    @property
    def diagnosis(self) -> Diagnosis:
        return diagnose_summary(self.summary)

    def report(self) -> str:
        s = self.summary
        pct = lambda k: f"{100 * s[k + '_mean']:.2f} ± {100 * s[k + '_std']:.2f}"  # noqa: E731
        origin = "resultados en caché (no se reentrena)" if self.cached else "entrenado ahora"
        return (
            f"#### {self.spec.exp_id} — {self.spec.name} (padre: {self.spec.parent or '—'})\n\n"
            f"- *Diagnóstico previo:* {self.spec.diagnosis}\n"
            f"- *Hipótesis:* {self.spec.hypothesis}\n"
            f"- *Cambio:* {self.spec.change}\n\n"
            f"{self.spec.label()} · "
            f"{s['n_params']:,} parámetros · {s['n_seeds']} semillas · {origin}\n\n"
            f"| | Error (%) | Pérdida |\n|---|---|---|\n"
            f"| Entrenamiento | {pct('train_error')} | {s['train_loss_mean']:.4f} |\n"
            f"| Validación (dev) | {pct('dev_error')} | {s['dev_loss_mean']:.4f} |\n\n"
            f"Épocas ejecutadas: {s['epochs_run_mean']:.0f} · mejor época (mín. pérdida dev): "
            f"{s['best_epoch_mean']:.0f}\n\n{self.diagnosis.text()}"
        )


def _summarise(per_seed: list[dict[str, Any]], n_params: int, data: DevData, n_train: int) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_seeds": len(per_seed), "n_params": n_params,
                               "n_train": n_train, "n_dev": data.dev.n}
    for key in METRIC_KEYS:
        values = np.array([r[key] for r in per_seed], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    summary["duration_s"] = float(sum(r["duration_s"] for r in per_seed))
    return summary


def train_one_seed(spec: ExperimentSpec, seed: int, data: DevData, verbose: int = 0,
                   return_model: bool = False):
    configure_determinism()
    keras.utils.set_random_seed(seed)
    train = subsample(data.train, spec.train.train_fraction)
    steps_per_epoch = int(np.ceil(train.n / spec.train.batch_size))
    model = build_mlp(spec.model, spec.train, data.input_dim, name=spec.exp_id,
                      adapt_data=train.x, steps_per_epoch=steps_per_epoch)
    callbacks = []
    if spec.train.early_stopping_patience is not None:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=spec.train.early_stopping_patience, restore_best_weights=True))
    start = time.perf_counter()
    hist = model.fit(train.x, train.t, validation_data=(data.dev.x, data.dev.t),
                     batch_size=spec.train.batch_size, epochs=spec.train.epochs,
                     callbacks=callbacks, verbose=verbose, shuffle=True)
    duration = time.perf_counter() - start
    history = pd.DataFrame(hist.history)
    history.index = np.arange(1, len(history) + 1)
    history.index.name = "epoch"
    # Final metrics in inference mode (dropout off, BN running statistics).
    train_loss, train_acc = model.evaluate(train.x, train.t, batch_size=4096, verbose=0)
    dev_loss, dev_acc = model.evaluate(data.dev.x, data.dev.t, batch_size=4096, verbose=0)
    best_epoch = int(history["val_loss"].idxmin()) if callbacks else len(history)
    dev_proba = model.predict(data.dev.x, batch_size=4096, verbose=0).ravel()
    result = {
        "seed": seed,
        "train_loss": float(train_loss), "train_error": 1.0 - float(train_acc),
        "dev_loss": float(dev_loss), "dev_error": 1.0 - float(dev_acc),
        "avoidable_bias": 1.0 - float(train_acc) - config.BAYES_ERROR,
        "variance": float(train_acc) - float(dev_acc),
        "epochs_run": len(history), "best_epoch": best_epoch,
        "duration_s": duration, "n_params": int(model.count_params()), "n_train": train.n,
    }
    if return_model:
        return result, history, dev_proba, model
    return result, history, dev_proba


def find_run_dir(exp_id: str, runs_dir: Path = config.RUNS_DIR) -> Path | None:
    matches = sorted(Path(runs_dir).glob(f"{exp_id}_*"))
    return matches[0] if matches else None


def load_spec(exp_id: str, runs_dir: Path = config.RUNS_DIR) -> ExperimentSpec | None:
    run_dir = find_run_dir(exp_id, runs_dir)
    if run_dir is None or not (run_dir / "spec.json").exists():
        return None
    return ExperimentSpec.from_dict(json.loads((run_dir / "spec.json").read_text())["spec"])


def load_result(exp_id: str, runs_dir: Path = config.RUNS_DIR) -> ExperimentResult:
    run_dir = find_run_dir(exp_id, runs_dir)
    if run_dir is None or not (run_dir / "metrics.json").exists():
        raise FileNotFoundError(f"No completed run for {exp_id}")
    spec = ExperimentSpec.from_dict(json.loads((run_dir / "spec.json").read_text())["spec"])
    metrics = json.loads((run_dir / "metrics.json").read_text())
    histories = [pd.read_csv(run_dir / f"history_seed{r['seed']}.csv", index_col="epoch")
                 for r in metrics["per_seed"]]
    return ExperimentResult(spec, metrics["summary"], metrics["per_seed"], histories, run_dir, cached=True)


def run_experiment(spec: ExperimentSpec, data: DevData, registry: Registry | None = None,
                   runs_dir: Path = config.RUNS_DIR, show: bool = True, plot: bool = True,
                   export_figure: bool = True) -> ExperimentResult:
    """Train ``spec`` on every seed, or load it if it was already trained.

    Re-using an ID with a different configuration raises
    :class:`ExperimentConflictError`: a change always needs a new ID, so no
    previous result is ever overwritten.
    """
    registry = registry or default_registry()
    runs_dir = Path(runs_dir)
    config_hash = spec.config_hash(data.data_fingerprint, data.splits_fingerprint)

    existing_dir = find_run_dir(spec.exp_id, runs_dir)
    run_dir = runs_dir / f"{spec.exp_id}_{spec.name}"
    if existing_dir is not None:
        stored = json.loads((existing_dir / "spec.json").read_text())
        if existing_dir.name != run_dir.name or stored["config_hash"] != config_hash:
            raise ExperimentConflictError(
                f"{spec.exp_id} ya existe ({existing_dir.name}) con otra configuración o nombre. "
                "Cualquier cambio requiere un ID nuevo: los experimentos registrados son inmutables.")
        if (existing_dir / "metrics.json").exists():
            previous = {k: stored["spec"][k] for k in spec.narrative_dict()}
            if previous != spec.narrative_dict():
                registry.append("spec_revision", {
                    "exp_id": spec.exp_id, "previous": previous, "current": spec.narrative_dict()})
                stored["spec"] = spec.to_dict()
                (existing_dir / "spec.json").write_text(json.dumps(stored, indent=2, ensure_ascii=False) + "\n")
            result = load_result(spec.exp_id, runs_dir)
            _present(result, show, plot, export_figure)
            return result

    parent_spec = load_spec(spec.parent, runs_dir) if spec.parent else None
    if spec.parent and parent_spec is None:
        raise KeyError(f"Parent experiment {spec.parent} has not been run")
    diff = config_diff(parent_spec, spec)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "spec.json").write_text(json.dumps(
        {"spec": spec.to_dict(), "config_hash": config_hash, "changed_fields": diff},
        indent=2, ensure_ascii=False) + "\n")

    if show:
        changed = ", ".join(f"`{d['field']}`: {d['from']} → {d['to']}" for d in diff) or "—"
        warn = ("\n\n⚠️ Cambia más de un campo de configuración respecto al padre; la justificación debe "
                "explicarlo." if len([d for d in diff if d['field'] != 'seeds']) > 1 else "")
        show_markdown(f"Entrenando **{spec.exp_id}** ({len(spec.seeds)} semillas). "
                      f"Cambios respecto a {spec.parent or '—'}: {changed}{warn}")

    per_seed, histories = [], []
    for seed in spec.seeds:
        result, history, dev_proba = train_one_seed(spec, seed, data)
        per_seed.append(result)
        histories.append(history)
        history.to_csv(run_dir / f"history_seed{seed}.csv")
        np.save(run_dir / f"dev_proba_seed{seed}.npy", dev_proba.astype("float32"))

    summary = _summarise(per_seed, per_seed[0]["n_params"], data, per_seed[0]["n_train"])
    (run_dir / "metrics.json").write_text(json.dumps(
        {"summary": summary, "per_seed": per_seed}, indent=2) + "\n")
    registry.append("run", {
        **spec.identity_dict(), **spec.narrative_dict(), "config": spec.config_dict(),
        "config_hash": config_hash, "changed_fields": diff,
        "data_fingerprint": data.data_fingerprint, "splits_fingerprint": data.splits_fingerprint,
        "versions": {"tensorflow": tf.__version__, "keras": keras.__version__},
        "summary": summary, "per_seed": per_seed,
        "run_dir": str(run_dir.relative_to(config.PROJECT_ROOT)) if run_dir.is_relative_to(config.PROJECT_ROOT)
        else str(run_dir),
    })
    out = ExperimentResult(spec, summary, per_seed, histories, run_dir, cached=False)
    _present(out, show, plot, export_figure)
    return out


def _present(result: ExperimentResult, show: bool, plot: bool, export_figure: bool) -> None:
    if show:
        show_markdown(result.report())
    if plot or export_figure:
        import matplotlib.pyplot as plt

        from .plotting import plot_learning_curves, save_figure

        fig = plot_learning_curves(result.histories, f"{result.spec.exp_id} · {result.spec.model.architecture()}")
        if export_figure:
            save_figure(fig, f"curves_{result.spec.exp_id}", extra_dirs=[result.run_dir])
        if plot:
            plt.show()
        else:
            plt.close(fig)


def freeze_final_spec(exp_id: str, seed: int, justification: str, registry: Registry | None = None) -> Path:
    """Freeze the chosen configuration before touching the test set.

    Writes ``experiments/final_spec.json`` (refusing to overwrite it) and
    records the decision as a ``note`` in the registry.
    """
    from .tracking import log_note

    registry = registry or default_registry()
    if config.FINAL_SPEC_FILE.exists():
        raise FileExistsError("final_spec.json ya existe: el modelo final ya está congelado.")
    spec = load_spec(exp_id)
    if spec is None:
        raise KeyError(f"{exp_id} has not been run")
    config.FINAL_SPEC_FILE.write_text(json.dumps(
        {"exp_id": exp_id, "seed": seed, "justification": justification, "spec": spec.to_dict()},
        indent=2, ensure_ascii=False) + "\n")
    log_note("FINAL", f"Modelo final congelado: {exp_id} (semilla {seed})", justification,
             kind="decision", registry=registry)
    return config.FINAL_SPEC_FILE
