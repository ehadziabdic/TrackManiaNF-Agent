"""Raw-result and figure saving for the proposal runs.

Rule from the proposal: raw results are saved before any figure is drawn.
Every training run therefore writes `metrics.json` and `losses.csv` first,
then its PNG graphs, always under `output/` (singular).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _subsample(values, max_points: int = 5000):
    arr = np.asarray(values, dtype=float)
    if len(arr) <= max_points or len(arr) == 0:
        return np.arange(len(arr)), arr
    idx = np.linspace(0, len(arr) - 1, max_points).astype(int)
    return idx, arr[idx]


def save_losses_csv(path: Path, histories: dict[str, list[float]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lengths = {k: len(v) for k, v in histories.items() if v}
    max_len = max(lengths.values(), default=0)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step", *histories.keys()])
        for i in range(max_len):
            writer.writerow([i, *[histories[k][i] if i < len(histories.get(k, [])) else "" for k in histories]])
    return path


def plot_loss_curves(histories: dict[str, list[float]], out_path: Path, title: str = "") -> Path | None:
    """Plot every loss history on one axes. Returns None if there is no data."""
    series = {k: v for k, v in histories.items() if v}
    if not series:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, values in series.items():
        x, y = _subsample(values)
        ax.plot(x, y, linewidth=1.0, label=name)
    ax.set_xlabel("update")
    ax.set_ylabel("loss")
    ax.set_title(title or "Training losses")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_run_outputs(run_dir: Path, metrics: dict, histories: dict[str, list[float]], title: str = "") -> dict:
    """Save raw results first, then figures. Returns the paths written."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    # 1. Raw results first (proposal rule).
    metrics_path = run_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    written["metrics"] = str(metrics_path)

    losses_csv = run_dir / "losses.csv"
    save_losses_csv(losses_csv, histories)
    written["losses_csv"] = str(losses_csv)

    # 2. Figures.
    loss_png = run_dir / "loss_curve.png"
    if plot_loss_curves(histories, loss_png, title=title or f"Losses: {metrics.get('method')} / {metrics.get('dataset')}") is not None:
        written["loss_curve"] = str(loss_png)
    return written


def plot_grouped_bars(
    categories: list[str],
    series: dict[str, tuple[list[float], list[float]]],
    ylabel: str,
    out_path: Path,
    title: str = "",
) -> Path | None:
    """Grouped bar chart with mean +- std error bars. Series values may be None."""
    if not series:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_cat = len(categories)
    n_series = len(series)
    width = min(0.8 / max(1, n_series), 0.35)
    x = np.arange(n_cat)
    fig, ax = plt.subplots(figsize=(max(8, n_cat * 1.6), 5))
    for j, (label, (means, stds)) in enumerate(series.items()):
        means_arr = np.array([np.nan if v is None else v for v in means], dtype=float)
        stds_arr = np.array([0.0 if v is None else v for v in stds], dtype=float)
        positions = x + (j - (n_series - 1) / 2) * width
        ax.bar(positions, means_arr, width=width, label=label, yerr=stds_arr, capsize=3, error_kw={"linewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
