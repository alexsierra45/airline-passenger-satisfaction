"""Figures for the notebooks and the LaTeX report (one consistent style).

Colour roles (fixed, never cycled): train = blue, dev = orange, test = aqua;
reference levels (Bayes error / target accuracy) are drawn as a dashed neutral
line. Figures go to ``report/figures`` as vector PDF so the report is
self-contained, and optionally as PNG next to the run that produced them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

TRAIN_COLOR = "#2a78d6"
DEV_COLOR = "#eb6834"
TEST_COLOR = "#1baf7a"
REFERENCE_COLOR = "#52514e"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"
SEQUENTIAL_BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def apply_style() -> None:
    matplotlib.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
            "pdf.fonttype": 42,
        }
    )


apply_style()


def save_figure(fig: plt.Figure, name: str, extra_dirs: Sequence[Path] = ()) -> Path:
    """Save ``fig`` as PDF in report/figures (and PNG in each of ``extra_dirs``)."""
    config.REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = config.REPORT_FIGURES_DIR / f"{name}.pdf"
    fig.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})  # reproducible bytes
    for d in extra_dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(d) / f"{name}.png")
    return pdf_path


def _stack(histories: Sequence[pd.DataFrame], column: str) -> np.ndarray:
    """Seeds x epochs matrix, NaN-padded (early stopping gives ragged runs)."""
    n_epochs = max(len(h) for h in histories)
    out = np.full((len(histories), n_epochs), np.nan)
    for i, h in enumerate(histories):
        out[i, : len(h)] = h[column].to_numpy()
    return out


def _band(ax, values: np.ndarray, color: str, label: str, scale: float = 1.0) -> None:
    epochs = np.arange(1, values.shape[1] + 1)
    mean = np.nanmean(values, axis=0) * scale
    std = np.nanstd(values, axis=0) * scale
    ax.plot(epochs, mean, color=color, label=label)
    if values.shape[0] > 1:
        ax.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)


def plot_learning_curves(
    histories: Sequence[pd.DataFrame],
    title: str,
    bayes_error: float = config.BAYES_ERROR,
) -> plt.Figure:
    """Accuracy and loss per epoch, mean ± std over seeds."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(10, 3.6))
    _band(ax_acc, _stack(histories, "binary_accuracy"), TRAIN_COLOR, "Entrenamiento", scale=100)
    _band(ax_acc, _stack(histories, "val_binary_accuracy"), DEV_COLOR, "Validación (dev)", scale=100)
    ax_acc.axhline(100 * (1 - bayes_error), color=REFERENCE_COLOR, linestyle="--", linewidth=1.2,
                   label=f"Objetivo {100 * (1 - bayes_error):.0f} % (error Bayes)")
    ax_acc.set_xlabel("Época")
    ax_acc.set_ylabel("Binary accuracy (%)")
    ax_acc.set_title("Acierto")
    ax_acc.legend(loc="lower right")

    _band(ax_loss, _stack(histories, "loss"), TRAIN_COLOR, "Entrenamiento")
    _band(ax_loss, _stack(histories, "val_loss"), DEV_COLOR, "Validación (dev)")
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Binary cross-entropy")
    ax_loss.set_title("Pérdida")
    ax_loss.legend(loc="upper right")

    n = len(histories)
    fig.suptitle(f"{title}  ·  media ± desv. típica sobre {n} semilla{'s' if n > 1 else ''}",
                 color=TEXT_PRIMARY, fontsize=11)
    fig.tight_layout()
    return fig


def plot_bias_variance(
    rows: Sequence[tuple[str, dict]],
    title: str = "Descomposición del error por experimento",
    bayes_error: float = config.BAYES_ERROR,
) -> plt.Figure:
    """Dumbbell chart: train error (blue) → dev error (orange) per experiment.

    Distance from the Bayes line to the blue dot is the avoidable bias; the
    length of the grey connector is the variance.
    """
    labels = [label for label, _ in rows]
    tr = np.array([s["train_error_mean"] for _, s in rows]) * 100
    tr_sd = np.array([s["train_error_std"] for _, s in rows]) * 100
    dv = np.array([s["dev_error_mean"] for _, s in rows]) * 100
    dv_sd = np.array([s["dev_error_std"] for _, s in rows]) * 100
    y = np.arange(len(rows))[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.4))
    ax.hlines(y, np.minimum(tr, dv), np.maximum(tr, dv), color=GRID_COLOR, linewidth=3, zorder=1)
    ax.errorbar(tr, y, xerr=tr_sd, fmt="o", color=TRAIN_COLOR, markersize=7, capsize=0,
                markeredgecolor="white", markeredgewidth=1.5, label="Error de entrenamiento", zorder=3)
    ax.errorbar(dv, y, xerr=dv_sd, fmt="o", color=DEV_COLOR, markersize=7, capsize=0,
                markeredgecolor="white", markeredgewidth=1.5, label="Error de validación (dev)", zorder=3)
    ax.axvline(100 * bayes_error, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2,
               label=f"Error Bayes ({100 * bayes_error:.0f} %)")
    for yi, d, sd in zip(y, dv, dv_sd):
        ax.annotate(f"{d:.2f}", (d + sd, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT_SECONDARY)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Error (%)")
    # Dot plot: no zero baseline needed; keep the Bayes line in view.
    ax.set_xlim(left=max(0.0, np.floor(min((tr - tr_sd).min(), 100 * bayes_error) - 0.5)))
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14 - 0.2 / max(len(rows), 1)), ncol=3)
    fig.tight_layout()
    return fig


def plot_training_size_curve(
    sizes: Sequence[int],
    rows: Sequence[dict],
    title: str = "Curva de aprendizaje frente al tamaño del entrenamiento",
    bayes_error: float = config.BAYES_ERROR,
    figsize: tuple[float, float] = (6.5, 3.8),
) -> plt.Figure:
    """Train/dev error as a function of the number of training examples."""
    fig, ax = plt.subplots(figsize=figsize)
    for key, color, label in (("train", TRAIN_COLOR, "Entrenamiento"), ("dev", DEV_COLOR, "Validación (dev)")):
        mean = np.array([r[f"{key}_error_mean"] for r in rows]) * 100
        std = np.array([r[f"{key}_error_std"] for r in rows]) * 100
        ax.plot(sizes, mean, marker="o", markersize=6, color=color, label=label)
        ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)
    ax.axhline(100 * bayes_error, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2,
               label=f"Referencia ({100 * bayes_error:.0f} %)")
    ax.set_xlabel("Ejemplos de entrenamiento")
    ax.set_ylabel("Error (%)")
    ax.set_ylim(bottom=0)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], title: str) -> plt.Figure:
    """Confusion matrix with counts and row-normalised percentages."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", SEQUENTIAL_BLUES)
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(row_pct, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if row_pct[i, j] > 0.55 else TEXT_PRIMARY
            ax.text(j, i, f"{cm[i, j]}\n({100 * row_pct[i, j]:.1f} %)", ha="center", va="center",
                    color=color, fontsize=11)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Clase predicha")
    ax.set_ylabel("Clase real")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def plot_target_correlations(correlations: "pd.Series", title: str) -> plt.Figure:
    """Horizontal bars of each attribute's correlation with the target."""
    corr = correlations.sort_values()
    colors = [TRAIN_COLOR if v >= 0 else DEV_COLOR for v in corr.values]
    fig, ax = plt.subplots(figsize=(7, 0.24 * len(corr) + 1.2))
    ax.barh(range(len(corr)), corr.values, color=colors, height=0.7)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    ax.axvline(0, color=REFERENCE_COLOR, linewidth=0.8)
    ax.set_xlabel("Correlación de Pearson con satisfaction")
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    fig.tight_layout()
    return fig


# Fixed categorical order for comparing several experiments in one chart.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def plot_curves_comparison(
    items: Sequence[tuple[str, Sequence[pd.DataFrame]]],
    column: str = "val_loss",
    ylabel: str = "Pérdida en validación (dev)",
    title: str = "Comparación de la convergencia",
    figsize: tuple[float, float] = (7.5, 4.0),
) -> plt.Figure:
    """Mean curve (over seeds) of ``column`` for several experiments in one panel."""
    fig, ax = plt.subplots(figsize=figsize)
    for (label, histories), color in zip(items, CATEGORICAL):
        values = _stack(histories, column)
        scale = 100 if "accuracy" in column else 1.0
        _band(ax, values, color, label, scale=scale)
    ax.set_xlabel("Época")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_error_confidence(mean_proba: np.ndarray, t: np.ndarray, errors_per_example: np.ndarray,
                          n_seeds: int, title: str = "Confianza de los errores en dev",
                          figsize: tuple[float, float] = (7.0, 3.8)) -> plt.Figure:
    """Histogram of seed-averaged P(satisfied) for consistent vs sporadic errors."""
    fig, ax = plt.subplots(figsize=figsize)
    bins = np.linspace(0, 1, 21)
    consistent = errors_per_example == n_seeds
    sporadic = (errors_per_example > 0) & ~consistent
    ax.hist(mean_proba[sporadic], bins=bins, color=CATEGORICAL[2], label="Errores esporádicos (algunas semillas)",
            edgecolor="white", linewidth=1.5)
    ax.hist(mean_proba[consistent], bins=bins, color=DEV_COLOR, alpha=0.85,
            label=f"Errores consistentes (las {n_seeds} semillas)", edgecolor="white", linewidth=1.5)
    ax.axvline(0.5, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2, label="Umbral 0,5")
    ax.set_xlabel("P(satisfecho) media sobre semillas")
    ax.set_ylabel("Ejemplos de dev")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_feature_profile(profile: pd.DataFrame, title: str, width: float = 7.0) -> plt.Figure:
    """Horizontal bars of standardised mean differences (errors vs correct)."""
    effect = profile["diferencia (σ)"][::-1]
    fig, ax = plt.subplots(figsize=(width, 0.32 * len(effect) + 1.2))
    colors = [DEV_COLOR if v > 0 else TRAIN_COLOR for v in effect.values]
    ax.barh(range(len(effect)), effect.values, color=colors, height=0.65)
    ax.set_yticks(range(len(effect)), effect.index, fontsize=8)
    ax.axvline(0, color=REFERENCE_COLOR, linewidth=0.8)
    ax.set_xlabel("Diferencia de medias errores − aciertos (en desviaciones típicas)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_complexity_curve(
    rows: Sequence[tuple[str, dict]],
    title: str = "Error frente a complejidad del modelo",
    bayes_error: float = config.BAYES_ERROR,
    figsize: tuple[float, float] = (8.0, 4.4),
) -> plt.Figure:
    """Train/dev error vs number of parameters (lecture 2.1: bias-variance vs complexity).

    ``rows``: (label, run summary) for unregularized architectures. Points are
    sorted by parameter count; error bars are +-1 std over seeds.
    """
    rows = sorted(rows, key=lambda r: r[1]["n_params"])
    n = np.array([s["n_params"] for _, s in rows])
    fig, ax = plt.subplots(figsize=figsize)
    for key, color, label in (("train", TRAIN_COLOR, "Entrenamiento"), ("dev", DEV_COLOR, "Validación (dev)")):
        mean = np.array([s[f"{key}_error_mean"] for _, s in rows]) * 100
        std = np.array([s[f"{key}_error_std"] for _, s in rows]) * 100
        ax.errorbar(n, mean, yerr=std, color=color, marker="o", markersize=6, linewidth=1.8, capsize=0,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)
    dev = np.array([s["dev_error_mean"] for _, s in rows]) * 100
    for (lbl, _), x, y in zip(rows, n, dev):
        ax.annotate(lbl, (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=7, color=TEXT_SECONDARY)
    ax.axhline(100 * bayes_error, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2,
               label=f"Referencia ({100 * bayes_error:.0f} %)")
    ax.set_xscale("log")
    ax.margins(y=0.12)
    ax.set_xlabel("Número de parámetros (escala logarítmica)")
    ax.set_ylabel("Error (%)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_train_dev_bars(
    rows: Sequence[tuple[str, dict]],
    title: str,
    bayes_error: float = config.BAYES_ERROR,
    figsize: tuple[float, float] = (7.0, 3.6),
) -> plt.Figure:
    """Grouped bars: train error (blue) vs dev error (orange) per model, with the Bayes line.

    The gap between the dashed line and the blue bar is the avoidable bias; the gap
    between the blue and orange bars is the variance.
    """
    labels = [label for label, _ in rows]
    tr = np.array([s["train_error_mean"] for _, s in rows]) * 100
    tr_sd = np.array([s["train_error_std"] for _, s in rows]) * 100
    dv = np.array([s["dev_error_mean"] for _, s in rows]) * 100
    dv_sd = np.array([s["dev_error_std"] for _, s in rows]) * 100
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x - w / 2, tr, w, yerr=tr_sd, color=TRAIN_COLOR, label="Entrenamiento",
           error_kw={"elinewidth": 1, "ecolor": TEXT_SECONDARY}, edgecolor="white", linewidth=1.5)
    ax.bar(x + w / 2, dv, w, yerr=dv_sd, color=DEV_COLOR, label="Validación (dev)",
           error_kw={"elinewidth": 1, "ecolor": TEXT_SECONDARY}, edgecolor="white", linewidth=1.5)
    for xi, d, sd in zip(x, dv, dv_sd):
        ax.annotate(f"{d:.2f}".replace(".", ","), (xi + w / 2, d + sd), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT_SECONDARY)
    ax.axhline(100 * bayes_error, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2,
               label=f"Referencia ({100 * bayes_error:.0f} %)")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Error (%)")
    ax.set_ylim(0, max(dv + dv_sd) * 1.38)
    ax.grid(axis="x", visible=False)
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="upper left", ncol=3, columnspacing=1.0, handlelength=1.6)
    fig.tight_layout()
    return fig


def _smoothed_band(ax, values: np.ndarray, color: str, label: str, window: int, min_runs: int) -> None:
    """Mean ± std over runs, only where >= min_runs are still training, with a centred moving average."""
    active = np.sum(~np.isnan(values), axis=0)
    keep = active >= min(min_runs, values.shape[0])
    values = values[:, keep]
    epochs = np.arange(1, values.shape[1] + 1)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0)
    if window > 1:
        kernel = np.ones(window) / window
        pad = window // 2
        smooth = lambda v: np.convolve(np.pad(v, pad, mode="edge"), kernel, mode="valid")  # noqa: E731
        mean, std = smooth(mean), smooth(std)
    ax.plot(epochs, 100 * mean, color=color, label=label)
    if values.shape[0] > 1:
        ax.fill_between(epochs, 100 * (mean - std), 100 * (mean + std), color=color, alpha=0.18, linewidth=0)


def plot_error_curves(
    histories: Sequence[pd.DataFrame],
    title: str,
    bayes_error: float = config.BAYES_ERROR,
    figsize: tuple[float, float] = (5.0, 3.4),
    smooth_window: int = 5,
    min_runs: int = 3,
) -> plt.Figure:
    """Train vs dev error per epoch (mean ± std over repetitions), compact single panel.

    With early stopping the repetitions stop at different epochs: the curves are drawn only
    while at least ``min_runs`` repetitions are still training, the median stopping epoch is
    marked, and a centred moving average of ``smooth_window`` epochs is applied.
    """
    fig, ax = plt.subplots(figsize=figsize)
    train_err = 1.0 - _stack(histories, "binary_accuracy")
    dev_err = 1.0 - _stack(histories, "val_binary_accuracy")
    _smoothed_band(ax, train_err, TRAIN_COLOR, "Entrenamiento", smooth_window, min_runs)
    _smoothed_band(ax, dev_err, DEV_COLOR, "Validación (dev)", smooth_window, min_runs)
    ax.axhline(100 * bayes_error, color=REFERENCE_COLOR, linestyle="--", linewidth=1.2, label="Referencia (3 %)")
    lengths = [len(h) for h in histories]
    if len(set(lengths)) > 1:  # early stopping: runs of different length
        ax.axvline(float(np.median(lengths)), color=TEXT_SECONDARY, linestyle=":", linewidth=1.2,
                   label="Parada (mediana)")
    final_dev = np.nanmean([h["val_binary_accuracy"].iloc[-1] for h in histories])
    ax.set_ylim(0, max(6.0, 2.2 * 100 * (1 - final_dev)))
    ax.set_xlabel("Época")
    ax.set_ylabel("Error (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95)
    fig.tight_layout()
    return fig