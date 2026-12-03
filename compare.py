import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

METRICS = ["auroc", "average_precision", "balanced_accuracy", "macro_f1",
           "sensitivity", "specificity"]


def compare_external_uncertainty(root, external):
    if "combined" not in external.index.get_level_values("variant"):
        return
    scores = {}
    for variant in ("baseline", "combined"):
        for seed in external.loc[variant].index:
            path = root / f"{variant}-{seed}" / "external" / "predictions.csv"
            scores[variant, seed] = pd.read_csv(path).set_index("image_id").sort_index()
    reference = next(iter(scores.values()))
    if not reference.index.is_unique or not all(
        reference.label.equals(predictions.label) for predictions in scores.values()
    ):
        raise ValueError("External predictions must use the same uniquely identified labeled images.")
    positives = np.flatnonzero(reference.label.to_numpy() == 1)
    negatives = np.flatnonzero(reference.label.to_numpy() == 0)
    rng = np.random.default_rng(2026)
    draw = np.column_stack([
        rng.choice(group, (2000, len(group))) for group in (positives, negatives)
    ])
    rank_sums = {
        key: rankdata(predictions.melanoma_score.to_numpy()[draw], axis=1)[:, :len(positives)].sum(axis=1)
        for key, predictions in scores.items()
    }
    paired_deltas = [
        (rank_sums["combined", seed] - rank_sums["baseline", seed])
        / (len(positives) * len(negatives))
        for seed in external.loc["baseline"].index
    ]
    interval = np.quantile(np.mean(paired_deltas, axis=0), [0.025, 0.975])
    result = {
        "mean_delta_auroc": float((external.loc["combined"].auroc - external.loc["baseline"].auroc).mean()),
        "percentile_95_interval": interval.tolist(),
        "resamples": 2000,
        "bootstrap_seed": 2026,
        "resampling_unit": "PH2 lesion, stratified by reference class",
        "scope": "Fixed checkpoints and training seeds",
    }
    (root / "external_paired_bootstrap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="Summarize matched experiments.")
    parser.add_argument("run_dir", type=Path)
    root = parser.parse_args().run_dir
    paths = sorted(root.glob("*-*/*/metrics.json"))
    rows = pd.DataFrame(json.loads(path.read_text()) for path in paths)
    if rows.empty or rows.duplicated(["variant", "seed", "split"]).any():
        raise ValueError("Missing results or duplicate variant/seed/split combinations.")
    if (rows.groupby("split").manifest_sha256.nunique() != 1).any():
        raise ValueError("Methods used inconsistent test manifests.")
    pivot = rows.pivot(index=["variant", "seed"], columns="split", values=METRICS)
    if not {"internal", "external"}.issubset(pivot.columns.get_level_values(1)):
        raise ValueError("Both cohorts are required for every variant and seed.")
    if pivot.isna().any().any():
        raise ValueError("Missing metrics for an experiment or cohort.")
    external = pivot.xs("external", level=1, axis=1)
    internal = pivot.xs("internal", level=1, axis=1)
    if "baseline" not in external.index.get_level_values("variant"):
        raise ValueError("Baseline results are required for paired differences.")
    if any(set(part.index.get_level_values("seed")) != set(external.loc["baseline"].index)
           for _, part in external.groupby(level="variant")):
        raise ValueError("The variants must use identical seeds.")
    compare_external_uncertainty(root, external)
    gaps = (internal - external).add_prefix("internal_minus_external_")
    deltas = external.sub(external.loc["baseline"], level="seed").add_prefix("external_delta_")
    rows.to_csv(root / "comparison.csv", index=False)
    gaps.join(deltas).to_csv(root / "paired_differences.csv")
    grouped = rows.groupby(["variant", "split"])[METRICS]
    grouped.agg(["mean", "std"]).to_csv(root / "summary.csv")
    means = grouped.mean().auroc.unstack()
    errors = grouped.std().auroc.unstack().fillna(0)
    ax = means.plot.bar(yerr=errors, rot=15, ylim=(0, 1.05), capsize=3)
    ax.set_ylabel("AUROC")
    ax.set_xlabel("Training variant")
    ax.legend(title="Test cohort")
    ax.figure.savefig(root / "auroc.png", dpi=150, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
