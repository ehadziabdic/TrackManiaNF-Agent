"""Aggregate raw run metrics into tables and graphs.

Reads every `output/runs/**/metrics.json` written by train_offline.py and
writes, under the same output folder:
  * `aggregate_summary.csv`  method x dataset x gamma means/stds
  * `dataset_returns.csv`    logged-data return per dataset (deduplicated)
  * `graphs/*.png`           bar charts (offline action MSE, logged returns,
                             gamma comparison when both gammas are present)

True episode return / average speed come from the Unity evaluation JSONs on
a PC (`eval_policy.py`); if an `output/eval/` folder exists its files are
listed in `eval_files.csv` but not merged into the offline tables, because
offline proxies and game returns must never be plotted as the same quantity.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import proposal_config as pc  # noqa: E402
import reporting  # noqa: E402


def mean_sd(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None, None
    return statistics.fmean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def load_metrics(out_root: Path) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(out_root / "runs" / "**" / "metrics.json"), recursive=True)):
        with open(path, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="output", help="output folder written by train_offline.py")
    args = parser.parse_args()
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = REPO_ROOT / out_root

    rows = load_metrics(out_root)
    if not rows:
        print(f"no metrics.json under {out_root / 'runs'}; run train_offline.py first")
        return 1
    print(f"found {len(rows)} runs")

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r.get("method"), r.get("dataset"), r.get("gamma"))].append(r)

    aggregate_path = out_root / "aggregate_summary.csv"
    with open(aggregate_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "method", "dataset", "gamma", "n_seeds",
                "action_mse_clipped_mean", "action_mse_clipped_sd",
                "action_mse_raw_mean", "action_mse_raw_sd",
                "dataset_return_mean", "dataset_return_kind",
                "avg_speed_logged",
            ]
        )
        for (method, dataset, gamma), items in sorted(groups.items()):
            mse_mean, mse_sd = mean_sd([i.get("offline_action_mse_clipped") for i in items])
            raw_mean, raw_sd = mean_sd([i.get("offline_action_mse_raw") for i in items])
            writer.writerow(
                [
                    method, dataset, gamma, len(items),
                    mse_mean, mse_sd, raw_mean, raw_sd,
                    items[0].get("dataset_return_mean"), items[0].get("dataset_return_kind"),
                    items[0].get("avg_speed_logged"),
                ]
            )
    print(f"wrote {aggregate_path}")

    # Logged-data returns, deduplicated per dataset.
    by_dataset: dict[str, dict] = {}
    for r in rows:
        ds = r.get("dataset")
        if ds and ds not in by_dataset:
            by_dataset[ds] = {
                "dataset": ds,
                "dataset_return_mean": r.get("dataset_return_mean"),
                "dataset_return_sd": r.get("dataset_return_sd"),
                "dataset_return_kind": r.get("dataset_return_kind"),
                "dataset_return_n_episodes": r.get("dataset_return_n_episodes"),
                "avg_speed_logged": r.get("avg_speed_logged"),
                "paper_iql_return_ref": r.get("paper_iql_return_ref"),
            }
    returns_path = out_root / "dataset_returns.csv"
    with open(returns_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(next(iter(by_dataset.values())).keys()) if by_dataset else [])
        if by_dataset:
            writer.writeheader()
            for ds in pc.DATASET_ORDER:
                if ds in by_dataset:
                    writer.writerow(by_dataset.pop(ds))
            for row in by_dataset.values():
                writer.writerow(row)
    print(f"wrote {returns_path}")

    graphs_dir = out_root / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    # Graph 1: clipped offline action MSE by method x dataset (default gamma).
    default_gamma = pc.GAMMA_DEFAULT
    datasets = [d for d in pc.DATASET_ORDER if any(g[1] == d and g[2] == default_gamma for g in groups)]
    if datasets:
        series = {}
        for method in pc.METHODS:
            means, sds = [], []
            for ds in datasets:
                items = groups.get((method, ds, default_gamma), [])
                mean, sd = mean_sd([i.get("offline_action_mse_clipped") for i in items]) if items else (None, None)
                means.append(mean)
                sds.append(sd)
            if any(m is not None for m in means):
                series[method.upper()] = (means, sds)
        path = reporting.plot_grouped_bars(
            datasets, series, "action MSE vs dataset actions (clipped, lower is closer)",
            graphs_dir / "action_mse_by_method_dataset.png",
            title=f"Offline action MSE (mean +- sd over seeds), gamma={default_gamma}",
        )
        if path:
            print(f"wrote {path}")

    # Graph 2: logged-data returns.
    ordered = [d for d in pc.DATASET_ORDER if d in by_dataset or True]
    present = [d for d in pc.DATASET_ORDER if any(r.get("dataset") == d for r in rows)]
    if present:
        means = []
        kinds = []
        seen = {}
        for r in rows:
            seen.setdefault(r.get("dataset"), r)
        for ds in present:
            means.append(seen[ds].get("dataset_return_mean"))
            kinds.append(seen[ds].get("dataset_return_kind") or "")
        labels = [f"{d}\n({k})" if k else d for d, k in zip(present, kinds)]
        path = reporting.plot_grouped_bars(
            labels, {"logged data return": (means, [0.0] * len(means))},
            "episode return of the data itself", graphs_dir / "dataset_logged_returns.png",
            title="Logged-data return per dataset (exact for ordered, estimated for shuffled)",
        )
        if path:
            print(f"wrote {path}")

    # Graph 3: gamma comparison, only when both gammas were run.
    gammas = sorted({r.get("gamma") for r in rows if r.get("gamma") is not None})
    if len(gammas) > 1:
        series = {}
        for gamma in gammas:
            means, sds = [], []
            for ds in present:
                per_method = []
                for method in pc.METHODS:
                    per_method += [i.get("offline_action_mse_clipped") for i in groups.get((method, ds, gamma), [])]
                mean, sd = mean_sd(per_method)
                means.append(mean)
                sds.append(sd)
            series[f"gamma={gamma}"] = (means, sds)
        path = reporting.plot_grouped_bars(
            present, series, "action MSE clipped (mean over methods/seeds)",
            graphs_dir / "gamma_comparison.png", title="Gamma check: offline action MSE by dataset",
        )
        if path:
            print(f"wrote {path}")

    # List Unity eval files if present; never merge them with offline proxies.
    eval_dir = out_root / "eval"
    eval_files = sorted(glob.glob(str(eval_dir / "*.json"))) if eval_dir.exists() else []
    if eval_files:
        eval_csv = out_root / "eval_files.csv"
        with open(eval_csv, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file", "policy", "mean_return", "sd_return", "mean_speed"])
            for path in eval_files:
                try:
                    with open(path, encoding="utf-8") as jfh:
                        payload = json.load(jfh)
                    writer.writerow([os.path.basename(path), payload.get("policy"), payload.get("mean"), payload.get("sd"), payload.get("mean_speed_mean")])
                except Exception:
                    writer.writerow([os.path.basename(path), "", "", "", ""])
        print(f"wrote {eval_csv} ({len(eval_files)} Unity eval file(s), kept separate from offline metrics)")

    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
