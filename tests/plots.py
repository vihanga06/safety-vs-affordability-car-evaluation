# Plots for the paper. Every chart reads directly from the experiment summary
# or the dataset so the figures stay consistent with the tables.

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import CLASS_LABELS, compute_conflict_masks

ALGORITHMS = [
    ("hierarchical_safety_first", "Alg 1: hierarchical"),
    ("weighted_multi_attribute", "Alg 2: weighted"),
    ("data_derived_induction", "Alg 3: induction"),
]
COLOURS = ["#0072B2", "#E69F00", "#009E73"]
DPI = 300


# Set clean matplotlib defaults shared by all figures.
def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.alpha": 0.3,
        "axes.grid.axis": "y",
    })


# Print a value label directly above each bar.
def _label_bars(ax, bars, fmt="{:.2f}", size=8):
    for bar in bars:
        ax.annotate(fmt.format(bar.get_height()),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size)


# Save the figure at 300 DPI and close it to free memory.
def _save(fig, path):
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# Draw a 4x4 confusion matrix heatmap with cell counts.
def _heatmap(ax, matrix, cmap):
    ax.imshow(matrix, cmap=cmap)
    threshold = matrix.max() * 0.55 if matrix.size else 1
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    ax.set_xticks(range(len(CLASS_LABELS)), CLASS_LABELS)
    ax.set_yticks(range(len(CLASS_LABELS)), CLASS_LABELS)
    ax.grid(False)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")


# Figure 1: class counts for the whole dataset and for conflict groups C1 and C2.
def plot_class_distribution(full_df, path):
    c1, c2, _ = compute_conflict_masks(full_df)
    overall = full_df["class"].value_counts().reindex(CLASS_LABELS, fill_value=0)
    in_c1 = full_df.loc[c1, "class"].value_counts().reindex(CLASS_LABELS, fill_value=0)
    in_c2 = full_df.loc[c2, "class"].value_counts().reindex(CLASS_LABELS, fill_value=0)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    bars = left.bar(CLASS_LABELS, overall.values, color="#56B4E9", edgecolor="black")
    for bar in bars:
        share = bar.get_height() / len(full_df) * 100
        left.annotate(f"{int(bar.get_height())}\n({share:.1f}%)",
                      (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    left.set_ylim(0, overall.max() * 1.18)
    left.set_title(f"(A) Whole dataset (N = {len(full_df):,})")
    left.set_xlabel("Class")
    left.set_ylabel("Number of cars")

    x = np.arange(len(CLASS_LABELS))
    w = 0.38
    b1 = right.bar(x - w / 2, in_c1.values, w, color="#0072B2", edgecolor="black",
                   label=f"C1: safe but expensive (n = {int(c1.sum())})")
    b2 = right.bar(x + w / 2, in_c2.values, w, color="#D55E00", edgecolor="black",
                   label=f"C2: cheap but unsafe (n = {int(c2.sum())})")
    for group in (b1, b2):
        for bar in group:
            if bar.get_height() > 0:
                _label_bars(right, [bar], fmt="{:.0f}", size=9)
    right.set_xticks(x, CLASS_LABELS)
    right.set_ylim(0, max(in_c1.max(), in_c2.max()) * 1.3)
    right.set_title("(B) Conflict regimes")
    right.set_xlabel("Class")
    right.set_ylabel("Number of cars")
    right.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    _save(fig, path)


# Figure 2: accuracy and active macro F1 across the test set and conflict subsets.
def plot_overall_vs_conflict(summary, path):
    sizes = summary["dataset_summary"]["conflict_subsets_test_set"]
    subsets = [
        ("full_test_set", f"Full test set\n(n = {summary['dataset_summary']['test_size']})"),
        ("conflict_combined", f"Conflict set C\n(n = {sizes['combined_conflict_count']})"),
        ("conflict_c1_safe_expensive", f"C1: safe,\nexpensive (n = {sizes['c1_safe_expensive_count']})"),
        ("conflict_c2_unsafe_affordable", f"C2: cheap,\nunsafe (n = {sizes['c2_unsafe_affordable_count']})"),
    ]
    x = np.arange(len(subsets))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, metric, title, ylabel in (
        (axes[0], "accuracy", "(A) Accuracy", "Accuracy"),
        (axes[1], "active_macro_f1", "(B) Macro F1 (classes present)", "Macro F1"),
    ):
        for i, (key, label) in enumerate(ALGORITHMS):
            values = [summary["algorithms"][key]["subsets"][s][metric] for s, _ in subsets]
            bars = ax.bar(x + (i - 1) * width, values, width, color=COLOURS[i],
                          edgecolor="black", label=label)
            _label_bars(ax, bars)
        ax.set_xticks(x, [name for _, name in subsets])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path)


# Figures 3 and 5: side-by-side confusion matrices for the three main algorithms.
def plot_confusion_matrices(summary, subset, cmap, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (key, label) in zip(axes, ALGORITHMS):
        result = summary["algorithms"][key]["subsets"][subset]
        _heatmap(ax, np.array(result["confusion_matrix"]), cmap)
        ax.set_title(f"{label}\naccuracy = {result['accuracy']:.3f}")
    fig.tight_layout()
    _save(fig, path)


# Figure 4: per-class F1 scores on the full seed-42 test set.
def plot_per_class_f1(summary, path):
    x = np.arange(len(CLASS_LABELS))
    width = 0.26
    support = summary["algorithms"][ALGORITHMS[0][0]]["subsets"]["full_test_set"]["per_class"]

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, (key, label) in enumerate(ALGORITHMS):
        per_class = summary["algorithms"][key]["subsets"]["full_test_set"]["per_class"]
        bars = ax.bar(x + (i - 1) * width, [per_class[c]["f1"] for c in CLASS_LABELS],
                      width, color=COLOURS[i], edgecolor="black", label=label)
        _label_bars(ax, bars)
    ax.set_xticks(x, [f"{c}\n(n = {support[c]['support']})" for c in CLASS_LABELS])
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Class")
    ax.set_ylabel("F1 score")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    _save(fig, path)


# Figure 6: descriptive test-set sensitivity across Algorithm 2 weight and threshold setups.
def plot_weighted_sensitivity(sensitivity_df, path):
    weighted = sensitivity_df[sensitivity_df["algorithm_family"] == "weighted_multi_attribute"]
    measures = [
        ("full_test_accuracy", "Test accuracy", "#0072B2"),
        ("full_test_macro_f1", "Test macro F1", "#009E73"),
        ("conflict_c1_accuracy", "C1 accuracy", "#E69F00"),
        ("conflict_c2_accuracy", "C2 accuracy", "#D55E00"),
    ]
    x = np.arange(len(weighted))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10, 4.9))
    for i, (column, label, colour) in enumerate(measures):
        bars = ax.bar(x + (i - 1.5) * width, weighted[column].values, width,
                      color=colour, edgecolor="black", label=label)
        _label_bars(ax, bars, size=7.5)
    ax.set_xticks(x, [c.replace("_", "\n") for c in weighted["configuration"]])
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Weight / threshold configuration")
    ax.set_ylabel("Score")
    ax.legend(loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.suptitle("Descriptive test-set sensitivity (Algorithm 2, seed 42; not used for selection)",
                 fontsize=10.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    _save(fig, path)


# Figure 7: conflict false-approval rates and the C1 safety-versus-recall trade-off.
def plot_conflict_false_approvals(summary, path):
    systems = [
        ("hierarchical_safety_first", "alg1", "Alg 1\n(hier.)"),
        ("weighted_multi_attribute", "alg2", "Alg 2\n(weight.)"),
        ("data_derived_induction", "alg3", "Alg 3\n(default)"),
        ("data_derived_induction_tuned", "alg3_tuned", "Alg 3\n(tuned)"),
        ("baseline_majority", "baseline_a", "Base A\n(maj.)"),
        ("baseline_safety_stump", "baseline_b", "Base B\n(stump)"),
    ]
    all_seed42 = {**summary["algorithms"], **summary["baselines"]}
    systems = [(k, sk, lbl) for k, sk, lbl in systems if k in all_seed42]
    robust = summary.get("seed_robustness")
    use_robust = robust is not None and all(sk in robust for _, sk, _ in systems)

    x = np.arange(len(systems))
    fig, (left, right) = plt.subplots(1, 2, figsize=(14.6, 5.0))

    # Panel A: false-approval rate (%) on C, C1 and C2 across all six systems.
    subsets = [
        ("conflict_combined", "c_false_approval_rate", "Conflict C", "#0072B2"),
        ("conflict_c1_safe_expensive", "c1_false_approval_rate", "C1 (safe, exp.)", "#D55E00"),
        ("conflict_c2_unsafe_affordable", "c2_false_approval_rate", "C2 (cheap, unsafe)", "#CC79A7"),
    ]
    w = 0.26
    for idx, (sub_key, rob_col, label, colour) in enumerate(subsets):
        vals, errs = [], []
        for k, sk, _ in systems:
            if use_robust:
                v = robust[sk][rob_col]["mean"]
                sd = robust[sk][rob_col]["sd"] or 0.0
            else:
                v = all_seed42[k]["subsets"][sub_key]["false_approval_rate"]
                sd = 0.0
            vals.append((v or 0.0) * 100.0)
            errs.append(sd * 100.0)
        offset = (idx - 1) * w
        bars = left.bar(
            x + offset, vals, w, color=colour, edgecolor="black", label=label,
            yerr=errs if use_robust else None,
            capsize=2.5 if use_robust else 0,
            error_kw={"elinewidth": 0.9},
        )
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            left.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h + (err if use_robust else 0.0)),
                xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.8,
            )

    left.set_xticks(x, [lbl for _, _, lbl in systems])
    left.set_ylim(0, 128)
    left.set_yticks([0, 20, 40, 60, 80, 100])
    left.set_ylabel("False-approval rate (%)")
    left.set_title("(A) Conflict false approvals of true unacc\n" +
                   ("30-split mean ± SD" if use_robust else "Seed 42"))
    left.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel B: C1 false-approval rate beside approval recall and exact recall (n_valid = 29 in 30-split).
    fa_c1, app_rec, ex_rec = [], [], []
    n_valid_c1 = None
    for k, sk, _ in systems:
        if use_robust:
            fa_c1.append((robust[sk]["c1_false_approval_rate"]["mean"] or 0.0) * 100.0)
            app_rec.append((robust[sk]["c1_non_unacc_approval_recall"]["mean"] or 0.0) * 100.0)
            ex_rec.append((robust[sk]["c1_non_unacc_exact_recall"]["mean"] or 0.0) * 100.0)
            n_valid_c1 = robust[sk]["c1_non_unacc_approval_recall"]["n_valid"]
        else:
            sub = all_seed42[k]["subsets"]["conflict_c1_safe_expensive"]
            fa_c1.append((sub["false_approval_rate"] or 0.0) * 100.0)
            app_rec.append((sub["non_unacc_approval_recall"] or 0.0) * 100.0)
            ex_rec.append((sub["non_unacc_exact_recall"] or 0.0) * 100.0)

    b_fa = right.bar(x - w, fa_c1, w, color="#D55E00", edgecolor="black",
                     label="C1 false-approval rate (%)")
    b_app = right.bar(x, app_rec, w, color="#009E73", edgecolor="black",
                      label="C1 non-unacc approval recall (%)")
    b_ex = right.bar(x + w, ex_rec, w, color="#56B4E9", edgecolor="black",
                     label="C1 non-unacc exact recall (%)")
    for grp in (b_fa, b_app, b_ex):
        for bar in grp:
            h = bar.get_height()
            txt = "100" if abs(h - 100.0) < 0.05 else f"{h:.1f}"
            right.annotate(
                txt,
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=6.6,
            )

    right.set_xticks(x, [lbl for _, _, lbl in systems])
    right.set_ylim(0, 134)
    right.set_yticks([0, 20, 40, 60, 80, 100])
    right.set_ylabel("Percentage (%)")
    sub_b = f"30-split mean (recall n_valid = {n_valid_c1})" if use_robust else "Seed 42"
    right.set_title(f"(B) C1 safety-vs-recall trade-off\n{sub_b}")
    right.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig.tight_layout()
    _save(fig, path)


# Build and save all seven figures into results/figures/.
def generate_figures(full_df, summary, sensitivity_df, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    _style()
    plot_class_distribution(full_df, figures_dir / "fig1_class_distribution.png")
    plot_overall_vs_conflict(summary, figures_dir / "fig2_overall_vs_conflict_performance.png")
    plot_confusion_matrices(summary, "full_test_set", "Blues",
                            figures_dir / "fig3_confusion_matrices_full_test.png")
    plot_confusion_matrices(summary, "conflict_combined", "Oranges",
                            figures_dir / "fig5_confusion_matrices_conflict.png")
    plot_per_class_f1(summary, figures_dir / "fig4_per_class_f1_comparison.png")
    plot_weighted_sensitivity(sensitivity_df, figures_dir / "fig6_weighted_sensitivity_analysis.png")
    plot_conflict_false_approvals(summary, figures_dir / "fig7_conflict_false_approvals.png")


# Regenerate all seven figures from the saved results files.
if __name__ == "__main__":
    import json
    import pandas as pd
    from src.data_loader import load_car_dataset
    root = Path(__file__).resolve().parent.parent
    summary = json.loads((root / "results" / "metrics.json").read_text(encoding="utf-8"))
    sens = pd.read_csv(root / "results" / "sensitivity_analysis.csv")
    generate_figures(load_car_dataset(), summary, sens, root / "results" / "figures")
    print("Regenerated all 7 figures in results/figures/.")
