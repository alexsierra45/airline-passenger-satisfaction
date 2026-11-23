"""Bias / variance diagnosis against the Bayes error, with measurement noise.

Definitions (all in error rate, 1 - accuracy):

* avoidable bias = train error - Bayes error (3 %)
* variance       = dev error - train error

A quantity is called *significant* only when it exceeds twice its sampling
standard error. With ~2,600 dev examples the standard error of a ~5 % error
rate is ~0.4 pp, so differences below ~1 pp between single runs are not
distinguishable from noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import config


def binomial_se(error: float, n: int) -> float:
    """Standard error of an error rate measured on ``n`` independent examples."""
    return math.sqrt(max(error * (1 - error), 1e-12) / n)


@dataclass(frozen=True)
class Diagnosis:
    train_error: float
    dev_error: float
    avoidable_bias: float
    variance: float
    bias_tolerance: float
    variance_tolerance: float
    bias_significant: bool
    variance_significant: bool
    below_bayes: bool
    dominant: str  # "bias" | "variance" | "none"

    def text(self) -> str:
        pp = lambda v: f"{100 * v:+.2f} pp"  # noqa: E731
        lines = [
            f"- Sesgo evitable: {pp(self.avoidable_bias)} (umbral de ruido ±{100 * self.bias_tolerance:.2f} pp) "
            f"→ {'**significativo**' if self.bias_significant else 'no significativo'}",
            f"- Varianza: {pp(self.variance)} (umbral de ruido ±{100 * self.variance_tolerance:.2f} pp) "
            f"→ {'**significativa**' if self.variance_significant else 'no significativa'}",
        ]
        if self.below_bayes:
            lines.append(
                "- El error de entrenamiento está por debajo del error Bayesiano: la red está ajustando ruido "
                "de las etiquetas (memorización), lo que es en sí un síntoma de sobreajuste."
            )
        verdict = {
            "bias": "Problema dominante: **sesgo** (reducir error de entrenamiento).",
            "variance": "Problema dominante: **varianza** (reducir la brecha train-dev).",
            "none": "Ni sesgo ni varianza superan el ruido de medida: el modelo está en el límite medible.",
        }[self.dominant]
        lines.append(f"- {verdict}")
        return "\n".join(lines)


def diagnose(train_error: float, dev_error: float, n_train: int, n_dev: int,
             bayes_error: float = config.BAYES_ERROR) -> Diagnosis:
    se_train = binomial_se(train_error, n_train)
    se_dev = binomial_se(dev_error, n_dev)
    bias = train_error - bayes_error
    variance = dev_error - train_error
    bias_tol = 2 * se_train
    var_tol = 2 * math.sqrt(se_train**2 + se_dev**2)
    bias_sig = bias > bias_tol
    var_sig = variance > var_tol
    if bias_sig and (not var_sig or bias >= variance):
        dominant = "bias"
    elif var_sig:
        dominant = "variance"
    else:
        dominant = "none"
    return Diagnosis(
        train_error=train_error,
        dev_error=dev_error,
        avoidable_bias=bias,
        variance=variance,
        bias_tolerance=bias_tol,
        variance_tolerance=var_tol,
        bias_significant=bias_sig,
        variance_significant=var_sig,
        below_bayes=train_error < bayes_error - bias_tol,
        dominant=dominant,
    )


def diagnose_summary(summary: dict[str, Any]) -> Diagnosis:
    return diagnose(summary["train_error_mean"], summary["dev_error_mean"], summary["n_train"], summary["n_dev"])


def compare_dev_error(summary_a: dict[str, Any], summary_b: dict[str, Any]) -> dict[str, Any]:
    """Is B's dev error different from A's beyond seed-to-seed variability?

    Both runs are evaluated on the same dev set, so the relevant noise for the
    *difference* is the variability across seeds (the dev sampling error is
    shared). The absolute dev SE is still reported as the precision of each
    estimate as a predictor of unseen data.
    """
    delta = summary_b["dev_error_mean"] - summary_a["dev_error_mean"]
    se = math.sqrt(
        summary_a["dev_error_std"] ** 2 / summary_a["n_seeds"] + summary_b["dev_error_std"] ** 2 / summary_b["n_seeds"]
    )
    return {
        "delta_dev_error": delta,
        "seed_se": se,
        "significant": abs(delta) > 2 * max(se, 1e-12),
        "dev_se": binomial_se(summary_b["dev_error_mean"], summary_b["n_dev"]),
    }


# -- error analysis on the dev set (Ng, Machine Learning Yearning, ch. 14-16) ---

@dataclass(frozen=True)
class ErrorAnalysis:
    n_dev: int
    n_seeds: int
    errors_per_example: "np.ndarray"   # how many seeds misclassify each dev example
    mean_proba: "np.ndarray"           # P(satisfied) averaged over seeds
    t: "np.ndarray"
    mean_seed_error: float             # average single-network dev error
    ensemble_error: float              # error of the seed-averaged prediction

    @property
    def consistent(self) -> "np.ndarray":
        return self.errors_per_example == self.n_seeds

    @property
    def sporadic(self) -> "np.ndarray":
        return (self.errors_per_example > 0) & (self.errors_per_example < self.n_seeds)

    @property
    def confident_consistent(self) -> "np.ndarray":
        """Always wrong AND with high confidence on the wrong side (p>0.9 or p<0.1)."""
        wrong_conf = np.where(self.t == 1, self.mean_proba < 0.1, self.mean_proba > 0.9)
        return self.consistent & wrong_conf

    def summary(self) -> dict[str, float]:
        n = self.n_dev
        cons = self.consistent
        return {
            "error medio por red (%)": 100 * self.mean_seed_error,
            "error del promedio de semillas (%)": 100 * self.ensemble_error,
            "errores consistentes (% de dev)": 100 * cons.sum() / n,
            "errores esporádicos (% de dev)": 100 * self.sporadic.sum() / n,
            "consistentes con alta confianza (% de dev)": 100 * self.confident_consistent.sum() / n,
            "consistentes: falsos positivos": int((cons & (self.t == 0)).sum()),
            "consistentes: falsos negativos": int((cons & (self.t == 1)).sum()),
        }


def error_analysis(dev_proba: "np.ndarray", t: "np.ndarray", threshold: float = 0.5) -> ErrorAnalysis:
    """``dev_proba``: seeds x examples matrix of P(satisfied); ``t``: 0/1 labels."""
    import numpy as np

    t = np.asarray(t).astype(int)
    preds = (dev_proba >= threshold).astype(int)
    wrong = preds != t[None, :]
    mean_proba = dev_proba.mean(axis=0)
    return ErrorAnalysis(
        n_dev=len(t),
        n_seeds=dev_proba.shape[0],
        errors_per_example=wrong.sum(axis=0),
        mean_proba=mean_proba,
        t=t,
        mean_seed_error=float(wrong.mean()),
        ensemble_error=float(((mean_proba >= threshold).astype(int) != t).mean()),
    )


def feature_profile(frame: "pd.DataFrame", mask: "np.ndarray", top: int = 10) -> "pd.DataFrame":
    """Standardised mean difference of each attribute: errors (mask) vs. the rest."""
    a, b = frame[mask], frame[~mask]
    std = frame.std(ddof=0).replace(0, np.nan)
    effect = ((a.mean() - b.mean()) / std).dropna()
    out = pd.DataFrame({"media en errores": a.mean(), "media en aciertos": b.mean(), "diferencia (σ)": effect})
    return out.loc[effect.abs().sort_values(ascending=False).index[:top]]
