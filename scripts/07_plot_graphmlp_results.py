#!/usr/bin/env python
"""Regenerate the reported GraphMLP diagnostic and ablation figures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    ("macro_auroc_ovr", "Macro-AUROC"),
    ("macro_auprc_ovr", "Macro-AUPRC"),
    ("macro_f1", "Macro-F1"),
    ("balanced_accuracy", "Balanced accuracy"),
]


def setup():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.titlesize": 11,
        "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": "white",
    })


def panel(ax, label):
    ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontsize=15,
            fontweight="bold", va="top")


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_diagnostics(results, output):
    history = pd.read_csv(results / "GraphMLP_training_history.csv")
    train_test = pd.read_csv(results / "GraphMLP_train_test_metrics.csv")
    outer = pd.read_csv(results / "GraphMLP_outer_fold_metrics.csv")
    ablation = pd.read_csv(results / "GraphMLP_ablation_summary.csv").set_index("variant")
    cm = pd.read_csv(results / "GraphMLP_confusion_matrix.csv", index_col=0)

    h = history[history.variant == "GraphMLP_full"]
    hagg = h.groupby("epoch").agg(
        loss_mean=("training_loss", "mean"), loss_sd=("training_loss", "std"),
        auc_mean=("training_macro_auroc", "mean"), auc_sd=("training_macro_auroc", "std"),
    ).reset_index()

    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    grid = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(grid[0, 0]); ax2 = ax.twinx()
    x = hagg.epoch.to_numpy(float)
    lm = hagg.loss_mean.to_numpy(float); ls = hagg.loss_sd.fillna(0).to_numpy(float)
    am = hagg.auc_mean.to_numpy(float); ass = hagg.auc_sd.fillna(0).to_numpy(float)
    ax.plot(x, lm, color="#D94A45", lw=1.8); ax.fill_between(x, lm-ls, lm+ls, color="#D94A45", alpha=.15)
    ax2.plot(x, am, color="#2057A6", lw=1.8); ax2.fill_between(x, np.clip(am-ass,0,1), np.clip(am+ass,0,1), color="#2057A6", alpha=.12)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss", color="#D94A45")
    ax2.set_ylabel("Macro-AUROC", color="#2057A6"); ax2.set_ylim(0, 1.05)
    ax.set_title("Convergence across outer folds"); panel(ax, "A")

    ax = fig.add_subplot(grid[0, 1]); sub = train_test[train_test.variant == "GraphMLP_full"]
    labels = [label for _, label in METRICS]
    train, test, train_sd, test_sd = [], [], [], []
    for metric, _ in METRICS:
        for split, means, stds in [("train", train, train_sd), ("outer_test", test, test_sd)]:
            values = sub.loc[sub.split == split, metric]
            means.append(values.mean()); stds.append(values.std())
    loc = np.arange(4); width = .35
    ax.bar(loc-width/2, train, width, yerr=train_sd, color="#7D8FA6", label="Training", capsize=2)
    ax.bar(loc+width/2, test, width, yerr=test_sd, color="#2057A6", label="Outer test", capsize=2)
    ax.set_xticks(loc); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylim(0, 1.15); ax.set_ylabel("Score"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Training vs outer-test performance"); panel(ax, "B")

    ax = fig.add_subplot(grid[0, 2])
    values = [outer.loc[outer.variant == "GraphMLP_full", m].dropna().values for m, _ in METRICS]
    violin = ax.violinplot(values, showmeans=False, showmedians=False, showextrema=False)
    for body in violin["bodies"]: body.set_facecolor("#4D83C2"); body.set_alpha(.4)
    boxes = ax.boxplot(values, widths=.22, patch_artist=True, showfliers=False,
                       medianprops={"color":"#D94A45", "linewidth":1.4})
    for item in boxes["boxes"]: item.set_facecolor("white")
    ax.set_xticks(range(1,5)); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylim(0,1.05); ax.set_ylabel("Outer-fold score")
    ax.set_title("Stability across 50 outer folds"); panel(ax, "C")

    ax = fig.add_subplot(grid[1, 0:2])
    variants = ["GraphMLP_full", "No_graph_MLP", "GraphMLP_no_class_weight",
                "GraphMLP_no_adjustment", "GraphMLP_focal_loss"]
    names = ["Full GraphMLP", "No graph (MLP)", "No class weight", "No adjustment", "Focal loss"]
    plotted = [("macro_auroc_ovr", "Macro-AUROC", "#2057A6"),
               ("macro_f1", "Macro-F1", "#D94A45"),
               ("balanced_accuracy", "Balanced accuracy", "#6D9B62")]
    loc = np.arange(len(variants)); width = .24
    for j, (metric, label, color) in enumerate(plotted):
        means = [ablation.loc[v, metric+"_mean"] for v in variants]
        stds = [ablation.loc[v, metric+"_std"] for v in variants]
        ax.bar(loc+(j-1)*width, means, width, yerr=stds, label=label, color=color, capsize=2)
    ax.set_xticks(loc); ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8)
    ax.set_ylim(0,1.2); ax.set_ylabel("Outer-test score"); ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.set_title("GraphMLP ablation analysis"); panel(ax, "D")

    ax = fig.add_subplot(grid[1, 2]); matrix = cm.to_numpy(); image = ax.imshow(matrix, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i,j]), ha="center", va="center", fontsize=12,
                    color="white" if matrix[i,j] > matrix.max()/2 else "#222")
    classes = ["COVID-19", "H1N1", "Normal"]
    ax.set_xticks(range(3)); ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticks(range(3)); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
    ax.set_title("Aggregated confusion matrix"); panel(ax, "E")
    fig.colorbar(image, ax=ax, fraction=.045, pad=.03)
    fig.suptitle("GraphMLP diagnostics, stability, ablation, and classification errors",
                 fontsize=16, fontweight="bold")
    save(fig, output / "graphmlp_diagnostics.png")


def plot_comparison(results, benchmark_file, output):
    graph = pd.read_csv(results / "GraphMLP_ablation_summary.csv").set_index("variant")
    base = pd.read_csv(benchmark_file).set_index("model")
    models = ["GraphMLP", "Random forest", "XGBoost", "RBF-SVM", "GCN", "MLP"]
    keys = ["GraphMLP_full", "RandomForest", "XGBoost", "SVM_RBF", "GCN", "MLP"]
    colors = ["#2057A6", "#A6A6A6", "#A6A6A6", "#A6A6A6", "#D94A45", "#A6A6A6"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, (metric, title), letter in zip(axes.ravel(), METRICS, "ABCD"):
        means, stds = [], []
        for key in keys:
            row = graph.loc[key] if key == "GraphMLP_full" else base.loc[key]
            means.append(row[metric+"_mean"]); stds.append(row[metric+"_std"])
        loc = np.arange(len(models))
        ax.barh(loc, means, xerr=stds, color=colors, capsize=3, height=.67)
        ax.set_yticks(loc); ax.set_yticklabels(models); ax.invert_yaxis(); ax.set_xlim(0, 1.08)
        ax.set_xlabel("Score"); ax.set_title(title); ax.grid(axis="x", color="#E2E5EA", lw=.7)
        ax.set_axisbelow(True)
        for yi, value in enumerate(means):
            ax.text(min(value+.018, 1.02), yi, f"{value:.3f}", va="center", fontsize=8)
        panel(ax, letter)
    fig.suptitle("Selected model comparison using GraphMLP as the reference graph model",
                 fontsize=16, fontweight="bold")
    save(fig, output / "selected_model_comparison.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results/graphmlp")
    parser.add_argument("--output-dir", default="figures/reproduced")
    parser.add_argument("--benchmark-summary", default="results/benchmark/unified_model_summary.csv")
    args = parser.parse_args()
    results = Path(args.results_dir).resolve()
    output = Path(args.output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    setup(); plot_diagnostics(results, output)
    plot_comparison(results, Path(args.benchmark_summary).resolve(), output)
    print(output / "graphmlp_diagnostics.png")
    print(output / "selected_model_comparison.png")


if __name__ == "__main__":
    main()
