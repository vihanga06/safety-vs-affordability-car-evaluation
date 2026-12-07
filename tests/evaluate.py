# Run the full experiment (three rule-based algorithms, tuned Alg 3 and two baselines):
#   python -m src.evaluate
# Saves all tables, metrics JSON and figures to results/.

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    ATTRIBUTE_NAMES,
    CLASS_LABELS,
    DEFAULT_CV_SEED,
    DEFAULT_CV_SPLITS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_TEST_SIZE,
    compute_conflict_masks,
    conflict_regime_label,
    get_stratified_split,
    load_car_dataset,
)
from src.metrics import score_predictions
from src.plots import generate_figures
from src.rules_hierarchical import SafetyFirstHierarchicalClassifier
from src.rules_induction import (
    CV_FOLD_SIZE_NOTE,
    TUNING_GRID,
    SeparateAndConquerRuleLearner,
    tune_induction_hyperparameters,
)
from src.rules_weighted import WeightedMultiAttributeClassifier, get_sensitivity_configurations

SEED_STUDY_SEEDS = range(30)

CONFLICT_SUBSET_PREFIXES = (
    ("conflict_combined", "c"),
    ("conflict_c1_safe_expensive", "c1"),
    ("conflict_c2_unsafe_affordable", "c2"),
)

SYSTEM_KEY_MAP = [
    ("hierarchical_safety_first", "alg1", "Algorithm 1: Safety-First Hierarchical Rules"),
    ("weighted_multi_attribute", "alg2", "Algorithm 2: Weighted Multi-Attribute Rules"),
    ("data_derived_induction", "alg3", "Algorithm 3: Data-Derived Rule Induction"),
    ("data_derived_induction_tuned", "alg3_tuned", "Algorithm 3 (validation-tuned)"),
    ("baseline_majority", "baseline_a", "Baseline A: Majority-Class Classifier ('unacc')"),
    ("baseline_safety_stump", "baseline_b", "Baseline B: Single-Attribute Safety Stump"),
]

SENSITIVITY_ANALYSIS_NOTE = (
    "Descriptive post-hoc sensitivity sweep on the seed-42 test set; NOT used for model "
    "or hyperparameter selection. See induction_validation_tuning for training-only 5-fold CV tuning."
)

# (config name, min positives, min unacc positives, min precision, post-pruning)
INDUCTION_SETTINGS = [
    ("ind_fine_mincov1_unpruned", 1, 15, 0.80, False),
    ("ind_default_mincov2_pruned", 2, 28, 0.85, True),
    ("ind_strict_mincov4_prec90", 4, 32, 0.90, True),
    ("ind_conservative_mincov6", 6, 40, 0.90, True),
]


# Minimal prediction trace for the two reference baselines.
@dataclass
class BaselineTrace:
    predicted_class: str
    is_fallback: bool


# Baseline A: always predicts the most common class in the training split.
class MajorityClassBaseline:

    explicit_rule_count = 0
    total_rule_count = 1

    # Record the most frequent class in the training split.
    def fit(self, X_train, y_train):
        self.majority_class_ = str(y_train.value_counts().index[0])
        return self

    # Predict the stored majority class for every row, flagged as fallback.
    def predict_with_trace(self, X):
        return [BaselineTrace(self.majority_class_, True) for _ in range(len(X))]


# Baseline B: single-attribute stump on safety ('acc' if high, else 'unacc'; Holte, 1993).
class SingleAttributeSafetyBaseline:

    explicit_rule_count = 2
    total_rule_count = 2

    # Predict 'acc' when safety is high and 'unacc' otherwise.
    def predict_with_trace(self, X):
        return [BaselineTrace("acc" if s == "high" else "unacc", s not in ("low", "med", "high"))
                for s in X["safety"]]


# Extract predicted class labels from a list of traces as a pandas Series.
def as_series(traces, index):
    return pd.Series([t.predicted_class for t in traces], index=index)


# Extract fallback flags from a list of traces as a boolean Series.
def fallback_series(traces, index):
    return pd.Series([bool(t.is_fallback) for t in traces], index=index)


# Build boolean masks for the full test set, conflict regimes and non-conflict cars.
def build_subsets(split):
    return {
        "full_test_set": pd.Series(True, index=split.X_test.index),
        "conflict_combined": split.test_conflict_mask,
        "conflict_c1_safe_expensive": split.test_c1_mask,
        "conflict_c2_unsafe_affordable": split.test_c2_mask,
        "non_conflict_subset": ~split.test_conflict_mask,
    }


# Score one classifier on every test subset mask.
def score_on_subsets(system, y_true, y_pred, fallback, subsets):
    return {
        name: score_predictions(
            y_true[mask], y_pred[mask], fallback[mask].tolist(),
            system.explicit_rule_count, system.total_rule_count,
        )
        for name, mask in subsets.items()
    }


# Score one descriptive sensitivity configuration on the seed-42 test set.
def sensitivity_row(family, name, parameters, system, split, subsets):
    traces = system.predict_with_trace(split.X_test)
    y_pred = as_series(traces, split.X_test.index)
    fallback = fallback_series(traces, split.X_test.index)
    scores = score_on_subsets(
        system, split.y_test, y_pred, fallback,
        {k: subsets[k] for k in ("full_test_set", "conflict_combined",
                                 "conflict_c1_safe_expensive", "conflict_c2_unsafe_affordable")},
    )
    full, both = scores["full_test_set"], scores["conflict_combined"]
    c1 = scores["conflict_c1_safe_expensive"]
    c2 = scores["conflict_c2_unsafe_affordable"]
    return {
        "evaluation_role": "descriptive_test_set_only_not_used_for_selection",
        "algorithm_family": family,
        "configuration": name,
        "parameters": parameters,
        "explicit_rule_count": system.explicit_rule_count,
        "full_test_accuracy": full["accuracy"],
        "full_test_macro_f1": full["macro_f1"],
        "conflict_combined_accuracy": both["accuracy"],
        "conflict_combined_macro_f1": both["macro_f1"],
        "conflict_combined_active_macro_f1": both["active_macro_f1"],
        "conflict_c1_accuracy": c1["accuracy"],
        "conflict_c2_accuracy": c2["accuracy"],
        "conflict_c_false_approval_count": both["false_approval_count"],
        "conflict_c_false_approval_rate": both["false_approval_rate"],
        "conflict_c1_false_approval_count": c1["false_approval_count"],
        "conflict_c1_false_approval_rate": c1["false_approval_rate"],
        "conflict_c2_false_approval_count": c2["false_approval_count"],
        "conflict_c2_false_approval_rate": c2["false_approval_rate"],
        "conflict_c_non_unacc_approval_recall": both["non_unacc_approval_recall"],
        "conflict_c_non_unacc_exact_recall": both["non_unacc_exact_recall"],
        "fallback_rate": full["fallback_rate"],
    }


# Evaluate descriptive weighted-scoring weight/threshold sweeps and induction pruning sweeps.
def sensitivity_table(split, subsets):
    rows = []
    for clf in get_sensitivity_configurations():
        w = clf.weights
        t = clf.thresholds
        parameters = (f"w_safety={w['safety']:.2f}, w_afford={w['buying'] + w['maint']:.2f}, "
                      f"thresh=({t['acc']:.2f}/{t['good']:.2f}/{t['vgood']:.2f})")
        rows.append(sensitivity_row("weighted_multi_attribute", clf.config_name,
                                    parameters, clf, split, subsets))

    for name, min_pos, min_unacc, min_prec, prune in INDUCTION_SETTINGS:
        learner = SeparateAndConquerRuleLearner(
            min_pos_coverage=min_pos, min_unacc_pos_coverage=min_unacc,
            min_rule_precision=min_prec, enable_post_pruning=prune,
        ).fit(split.X_train, split.y_train)
        parameters = f"min_pos_cov={min_pos}, min_prec={min_prec:.2f}, post_pruning={prune}"
        rows.append(sensitivity_row("data_derived_induction", name, parameters,
                                    learner, split, subsets))
    return pd.DataFrame(rows)


# Fraction of rows where two prediction Series match.
def rate(x, y):
    return round(float((x == y).mean()), 6)


# Proportion of test cars on which the three rule systems predict the same class.
def agreement(preds, mask=None):
    a, b, c = (preds[k] if mask is None else preds[k][mask] for k in ("alg1", "alg2", "alg3"))
    return {
        "alg1_vs_alg2": rate(a, b),
        "alg1_vs_alg3": rate(a, c),
        "alg2_vs_alg3": rate(b, c),
        "all_three_agree": round(float(((a == b) & (b == c)).mean()), 6),
    }


# Build per-record prediction traces for all test cars across the three algorithms.
def trace_table(split, traces, y_true):
    rows = []
    for i, (index, row) in enumerate(split.X_test.iterrows()):
        t1, t2, t3 = traces["alg1"][i], traces["alg2"][i], traces["alg3"][i]
        rows.append({
            "record_index": int(index),
            "conflict_regime": conflict_regime_label(row),
            **{a: row[a] for a in ATTRIBUTE_NAMES},
            "true_class": str(y_true.loc[index]),
            "alg1_pred": t1.predicted_class,
            "alg1_rule_id": t1.rule_id,
            "alg1_rule_desc": t1.rule_description,
            "alg2_pred": t2.predicted_class,
            "alg2_score": t2.composite_score,
            "alg2_rule_id": t2.rule_id,
            "alg2_rule_desc": t2.rule_description,
            "alg3_pred": t3.predicted_class,
            "alg3_rule_id": t3.rule_id,
            "alg3_rule_desc": t3.rule_description,
            "algorithms_disagree": len({t1.predicted_class, t2.predicted_class,
                                        t3.predicted_class}) > 1,
        })
    return pd.DataFrame(rows)


# Summarise class counts and conflict subset distributions for full and test splits.
def dataset_summary(full_df, split):
    c1, c2, both = compute_conflict_masks(full_df)

    # Count conflict rows and their class breakdown for one split.
    def block(y, m1, m2, mb):
        return {
            "c1_safe_expensive_count": int(m1.sum()),
            "c1_safe_expensive_class_dist": y[m1].value_counts().to_dict(),
            "c2_unsafe_affordable_count": int(m2.sum()),
            "c2_unsafe_affordable_class_dist": y[m2].value_counts().to_dict(),
            "combined_conflict_count": int(mb.sum()),
            "combined_conflict_class_dist": y[mb].value_counts().to_dict(),
        }

    return {
        "total_records": len(full_df),
        "attribute_names": ATTRIBUTE_NAMES,
        "class_labels": list(CLASS_LABELS),
        "full_class_distribution": full_df["class"].value_counts().to_dict(),
        "train_size": len(split.train_df),
        "test_size": len(split.test_df),
        "train_class_distribution": split.y_train.value_counts().to_dict(),
        "test_class_distribution": split.y_test.value_counts().to_dict(),
        "conflict_subsets_full_dataset": block(full_df["class"], c1, c2, both),
        "conflict_subsets_test_set": block(split.y_test, split.test_c1_mask,
                                           split.test_c2_mask, split.test_conflict_mask),
    }


# Pull false-approval and non-unacc recall fields for C, C1 and C2 into a flat dict.
def _conflict_row_fields(scores):
    fields = {}
    for subset_key, prefix in CONFLICT_SUBSET_PREFIXES:
        sub = scores[subset_key]
        fields[f"{prefix}_false_approval_count"] = sub["false_approval_count"]
        fields[f"{prefix}_false_approval_rate"] = sub["false_approval_rate"]
        fields[f"{prefix}_non_unacc_approval_recall"] = sub["non_unacc_approval_recall"]
        fields[f"{prefix}_non_unacc_exact_recall"] = sub["non_unacc_exact_recall"]
    return fields


# Repeat the evaluation across 30 stratified splits (seeds 0..29) to check how much
# the results vary with the split, tuning Algorithm 3 inside each training split only.
def _run_seed_study_internal(full_df, seeds=SEED_STUDY_SEEDS):
    rows, chosen_rows = [], []
    for seed in seeds:
        split = get_stratified_split(full_df, DEFAULT_TEST_SIZE, seed)
        subsets = build_subsets(split)
        tuning = tune_induction_hyperparameters(
            split.X_train, split.y_train,
            n_splits=DEFAULT_CV_SPLITS, cv_seed=DEFAULT_CV_SEED,
        )
        systems = {
            "alg1": SafetyFirstHierarchicalClassifier(),
            "alg2": WeightedMultiAttributeClassifier(),
            "alg3": SeparateAndConquerRuleLearner().fit(split.X_train, split.y_train),
            "alg3_tuned": tuning["best_model"],
            "baseline_a": MajorityClassBaseline().fit(split.X_train, split.y_train),
            "baseline_b": SingleAttributeSafetyBaseline(),
        }
        for name, system in systems.items():
            traces = system.predict_with_trace(split.X_test)
            y_pred = as_series(traces, split.X_test.index)
            fallback = fallback_series(traces, split.X_test.index)
            scores = score_on_subsets(system, split.y_test, y_pred, fallback, subsets)
            conflict_fields = _conflict_row_fields(scores)
            row = {
                "seed": int(seed),
                "system": name,
                "test_accuracy": scores["full_test_set"]["accuracy"],
                "test_macro_f1": scores["full_test_set"]["macro_f1"],
                "conflict_accuracy": scores["conflict_combined"]["accuracy"],
                "c1_accuracy": scores["conflict_c1_safe_expensive"]["accuracy"],
                "c2_accuracy": scores["conflict_c2_unsafe_affordable"]["accuracy"],
                "rule_count": system.explicit_rule_count,
                "fallback_rate": scores["full_test_set"]["fallback_rate"],
                **conflict_fields,
            }
            rows.append(row)
            if name == "alg3_tuned":
                cv_row = tuning["best_cv_row"]
                chosen_rows.append({
                    "seed": int(seed),
                    "min_unacc_pos_coverage": int(cv_row["min_unacc_pos_coverage"]),
                    "min_rule_precision": float(cv_row["min_rule_precision"]),
                    "min_pos_coverage": int(cv_row["min_pos_coverage"]),
                    "enable_post_pruning": bool(cv_row["enable_post_pruning"]),
                    "mean_val_macro_f1": cv_row["mean_val_macro_f1"],
                    "sd_val_macro_f1": cv_row["sd_val_macro_f1"],
                    "mean_val_accuracy": cv_row["mean_val_accuracy"],
                    "mean_val_rule_count": cv_row["mean_val_rule_count"],
                    "refit_rule_count": system.explicit_rule_count,
                    "test_accuracy": scores["full_test_set"]["accuracy"],
                    "test_macro_f1": scores["full_test_set"]["macro_f1"],
                    "conflict_accuracy": scores["conflict_combined"]["accuracy"],
                    "c1_accuracy": scores["conflict_c1_safe_expensive"]["accuracy"],
                    "c2_accuracy": scores["conflict_c2_unsafe_affordable"]["accuracy"],
                    **conflict_fields,
                    "fallback_rate": scores["full_test_set"]["fallback_rate"],
                })
    return pd.DataFrame(rows), pd.DataFrame(chosen_rows)


# Return the 30-split per-system metrics table.
def seed_study(full_df, seeds=SEED_STUDY_SEEDS):
    study_df, _ = _run_seed_study_internal(full_df, seeds=seeds)
    return study_df


# Compute mean, SD, min, max and valid-split count for every system and metric.
def summarise_seed_study(frame):
    columns = [
        "test_accuracy", "test_macro_f1", "conflict_accuracy", "c1_accuracy",
        "c2_accuracy", "rule_count", "fallback_rate",
    ]
    for _, prefix in CONFLICT_SUBSET_PREFIXES:
        columns.extend([
            f"{prefix}_false_approval_count",
            f"{prefix}_false_approval_rate",
            f"{prefix}_non_unacc_approval_recall",
            f"{prefix}_non_unacc_exact_recall",
        ])

    summary = {}
    for name, group in frame.groupby("system"):
        sys_stats = {}
        for col in columns:
            # Drop missing values before averaging: C2 has no non-unacc cars on any split,
            # and seed 9 happens to have no non-unacc cars in C1 or C (leaving n_valid = 29).
            valid = group[col].dropna()
            n_valid = int(len(valid))
            if n_valid == 0:
                sys_stats[col] = {"mean": None, "sd": None, "min": None, "max": None, "n_valid": 0}
            else:
                sd = round(float(valid.std(ddof=1)), 6) if n_valid >= 2 else None
                sys_stats[col] = {
                    "mean": round(float(valid.mean()), 6),
                    "sd": sd,
                    "min": round(float(valid.min()), 6),
                    "max": round(float(valid.max()), 6),
                    "n_valid": n_valid,
                }
        summary[name] = sys_stats
    summary["n_seeds"] = int(frame["seed"].nunique())
    return summary


# Build tidy seed-42 and 30-split rows for conflict_metrics.csv and metrics.json.
def _build_conflict_metrics_records(algorithms, baselines, seed_summary=None):
    all_systems = {**algorithms, **baselines}
    rows = []
    for sys_key, short_key, sys_title in SYSTEM_KEY_MAP:
        entry = all_systems[sys_key]
        for subset_key, prefix in CONFLICT_SUBSET_PREFIXES:
            sub = entry["subsets"][subset_key]
            rows.append({
                "evaluation": "seed_42",
                "system_key": sys_key,
                "short_key": short_key,
                "system_title": sys_title,
                "subset": subset_key,
                "n_samples": sub["n_samples"],
                "true_unacc_count": sub["true_unacc_count"],
                "non_unacc_count": sub["non_unacc_count"],
                "accuracy": sub["accuracy"],
                "accuracy_sd": None,
                "false_approval_count": sub["false_approval_count"],
                "false_approval_count_sd": None,
                "false_approval_rate": sub["false_approval_rate"],
                "false_approval_rate_sd": None,
                "non_unacc_approval_recall": sub["non_unacc_approval_recall"],
                "non_unacc_approval_recall_sd": None,
                "non_unacc_exact_recall": sub["non_unacc_exact_recall"],
                "non_unacc_exact_recall_sd": None,
                "n_valid_approval_recall": 1 if sub["non_unacc_approval_recall"] is not None else 0,
                "n_valid_exact_recall": 1 if sub["non_unacc_exact_recall"] is not None else 0,
            })

    if seed_summary is not None:
        acc_col_map = {
            "conflict_combined": "conflict_accuracy",
            "conflict_c1_safe_expensive": "c1_accuracy",
            "conflict_c2_unsafe_affordable": "c2_accuracy",
        }
        for sys_key, short_key, sys_title in SYSTEM_KEY_MAP:
            stats = seed_summary[short_key]
            for subset_key, prefix in CONFLICT_SUBSET_PREFIXES:
                acc_s = stats[acc_col_map[subset_key]]
                fac_s = stats[f"{prefix}_false_approval_count"]
                far_s = stats[f"{prefix}_false_approval_rate"]
                app_s = stats[f"{prefix}_non_unacc_approval_recall"]
                ex_s = stats[f"{prefix}_non_unacc_exact_recall"]
                rows.append({
                    "evaluation": "30_split_mean_sd",
                    "system_key": sys_key,
                    "short_key": short_key,
                    "system_title": sys_title,
                    "subset": subset_key,
                    "n_samples": None,
                    "true_unacc_count": None,
                    "non_unacc_count": None,
                    "accuracy": acc_s["mean"],
                    "accuracy_sd": acc_s["sd"],
                    "false_approval_count": fac_s["mean"],
                    "false_approval_count_sd": fac_s["sd"],
                    "false_approval_rate": far_s["mean"],
                    "false_approval_rate_sd": far_s["sd"],
                    "non_unacc_approval_recall": app_s["mean"],
                    "non_unacc_approval_recall_sd": app_s["sd"],
                    "non_unacc_exact_recall": ex_s["mean"],
                    "non_unacc_exact_recall_sd": ex_s["sd"],
                    "n_valid_approval_recall": app_s["n_valid"],
                    "n_valid_exact_recall": ex_s["n_valid"],
                })
    return rows


# Count how often each CV parameter combination and value won across the 30 splits.
def _summarise_chosen_params(chosen_df):
    combo_counts = {}
    for _, r in chosen_df.iterrows():
        key = (
            f"min_unacc={int(r['min_unacc_pos_coverage'])}, "
            f"min_prec={float(r['min_rule_precision']):.2f}, "
            f"min_pos={int(r['min_pos_coverage'])}, "
            f"prune={bool(r['enable_post_pruning'])}"
        )
        combo_counts[key] = combo_counts.get(key, 0) + 1
    combo_counts = dict(sorted(combo_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    marginal_counts = {}
    for col in ("min_unacc_pos_coverage", "min_rule_precision", "min_pos_coverage", "enable_post_pruning"):
        vc = chosen_df[col].value_counts()
        marginal_counts[col] = {str(k): int(v) for k, v in vc.items()}

    # Replace pandas NaN with None so metrics.json stays valid strict JSON (for example seed 9 recalls).
    per_split = [
        {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for rec in chosen_df.to_dict(orient="records")
    ]
    return {
        "n_splits": int(len(chosen_df)),
        "combo_counts": combo_counts,
        "marginal_counts": marginal_counts,
        "per_split_choices": per_split,
    }


# Run the full seed-42 experiment, 30-split study, CSV/JSON exports and figures.
def run_experiment(project_root=None, run_seed_study=True):
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    results_dir = root / "results"
    figures_dir = results_dir / "figures"
    for folder in (results_dir, figures_dir):
        folder.mkdir(parents=True, exist_ok=True)

    full_df = load_car_dataset(data_dir)
    split = get_stratified_split(full_df, DEFAULT_TEST_SIZE, DEFAULT_RANDOM_SEED)
    subsets = build_subsets(split)
    index = split.X_test.index

    # Tune Algorithm 3 inside the seed-42 training split only before touching the test set.
    tuning_42 = tune_induction_hyperparameters(
        split.X_train, split.y_train,
        n_splits=DEFAULT_CV_SPLITS, cv_seed=DEFAULT_CV_SEED,
    )
    grid_df = pd.DataFrame(tuning_42["grid_results"])
    grid_df.to_csv(results_dir / "alg3_cv_grid_seed42.csv", index=False)

    systems = {
        "hierarchical_safety_first": ("Algorithm 1: Safety-First Hierarchical Rules",
                                      "rule_based_algorithm", SafetyFirstHierarchicalClassifier()),
        "weighted_multi_attribute": ("Algorithm 2: Weighted Multi-Attribute Rules",
                                     "rule_based_algorithm", WeightedMultiAttributeClassifier()),
        "data_derived_induction": ("Algorithm 3: Data-Derived Rule Induction",
                                   "rule_based_algorithm",
                                   SeparateAndConquerRuleLearner().fit(split.X_train, split.y_train)),
        "data_derived_induction_tuned": ("Algorithm 3 (validation-tuned)",
                                         "rule_based_algorithm",
                                         tuning_42["best_model"]),
        "baseline_majority": ("Baseline A: Majority-Class Classifier ('unacc')",
                              "reference_baseline",
                              MajorityClassBaseline().fit(split.X_train, split.y_train)),
        "baseline_safety_stump": ("Baseline B: Single-Attribute Safety Stump",
                                  "reference_baseline", SingleAttributeSafetyBaseline()),
    }

    algorithms, baselines, per_class_rows = {}, {}, []
    traces, predictions = {}, {}
    for key, (title, category, system) in systems.items():
        system_traces = system.predict_with_trace(split.X_test)
        y_pred = as_series(system_traces, index)
        fallback = fallback_series(system_traces, index)
        scores = score_on_subsets(system, split.y_test, y_pred, fallback, subsets)

        for subset_name, result in scores.items():
            for label, stats in result["per_class"].items():
                per_class_rows.append({
                    "system_key": key, "system_title": title, "system_category": category,
                    "subset": subset_name, "class_label": label, **stats,
                })

        entry = {"title": title, "category": category,
                 "explicit_rule_count": system.explicit_rule_count,
                 "total_rule_count": system.total_rule_count, "subsets": scores}
        (algorithms if category == "rule_based_algorithm" else baselines)[key] = entry
        traces[key], predictions[key] = system_traces, y_pred

    short = {"alg1": "hierarchical_safety_first", "alg2": "weighted_multi_attribute",
             "alg3": "data_derived_induction"}
    trace_lists = {a: traces[k] for a, k in short.items()}
    pred_series = {a: predictions[k] for a, k in short.items()}

    all_traces = trace_table(split, trace_lists, split.y_test)
    disagreements = all_traces[(all_traces["conflict_regime"] != "non_conflict")
                               & all_traces["algorithms_disagree"]]
    disagreements.to_csv(results_dir / "conflict_disagreements.csv", index=False)

    agreement_summary = {
        "full_test_set": agreement(pred_series),
        "conflict_combined": {
            **agreement(pred_series, split.test_conflict_mask),
            "disagreement_count": int(len(disagreements)),
            "total_conflict_test_records": int(split.test_conflict_mask.sum()),
        },
    }

    sensitivity = sensitivity_table(split, subsets)
    sensitivity.to_csv(results_dir / "sensitivity_analysis.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(results_dir / "per_class_metrics.csv", index=False)

    # Locate the default Algorithm 3 settings in the CV grid for direct comparison.
    default_cv_row = next(
        row for row in tuning_42["grid_results"]
        if row["min_unacc_pos_coverage"] == 28
        and abs(row["min_rule_precision"] - 0.85) < 1e-9
        and row["min_pos_coverage"] == 2
        and row["enable_post_pruning"] is True
    )
    induction_tuning_summary = {
        "protocol": "Stratified 5-fold cross-validation inside training split only; refit on full training split",
        "selection_criterion": "mean_val_macro_f1 (tie-break: fewer mean_val_rule_count)",
        "cv_fold_size_note": CV_FOLD_SIZE_NOTE,
        "n_splits": tuning_42["n_splits"],
        "cv_seed": tuning_42["cv_seed"],
        "grid": {k: list(v) for k, v in TUNING_GRID.items()},
        "seed_42_chosen_params": tuning_42["best_params"],
        "seed_42_best_cv": tuning_42["best_cv_row"],
        "seed_42_default_cv": default_cv_row,
        "seed_42_grid_results": tuning_42["grid_results"],
        "seed_42_tuned_rules_table": tuning_42["best_model"].get_rule_table(),
        "seed_42_default_vs_tuned_agreement": rate(
            predictions["data_derived_induction"],
            predictions["data_derived_induction_tuned"],
        ),
    }

    summary = {
        "dataset_summary": dataset_summary(full_df, split),
        "algorithms": algorithms,
        "baselines": baselines,
        "pairwise_agreement": agreement_summary,
        "hierarchical_rules_table": systems["hierarchical_safety_first"][2].get_rule_table(),
        "induced_rules_table": systems["data_derived_induction"][2].get_rule_table(),
        "sensitivity_analysis_note": SENSITIVITY_ANALYSIS_NOTE,
        "sensitivity_analysis": sensitivity.to_dict(orient="records"),
        "induction_validation_tuning": induction_tuning_summary,
        "sample_conflict_disagreements": disagreements.head(15).to_dict(orient="records"),
    }

    seed_summary = None
    if run_seed_study:
        study, chosen_df = _run_seed_study_internal(full_df)
        study.to_csv(results_dir / "seed_robustness.csv", index=False)
        chosen_df.to_csv(results_dir / "alg3_cv_chosen_30splits.csv", index=False)
        seed_summary = summarise_seed_study(study)
        summary["seed_robustness"] = seed_summary
        summary["induction_validation_tuning"]["thirty_split_chosen_summary"] = _summarise_chosen_params(chosen_df)

    conflict_records = _build_conflict_metrics_records(algorithms, baselines, seed_summary=seed_summary)
    conflict_df = pd.DataFrame(conflict_records)
    conflict_df.to_csv(results_dir / "conflict_metrics.csv", index=False)
    summary["conflict_metrics_summary"] = {
        "seed_42": [r for r in conflict_records if r["evaluation"] == "seed_42"],
        "thirty_split_mean_sd": [r for r in conflict_records if r["evaluation"] == "30_split_mean_sd"],
    }

    (results_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )

    generate_figures(full_df, summary, sensitivity, figures_dir)
    return summary


# Run the full experiment and print a short seed-42 summary.
if __name__ == "__main__":
    result = run_experiment()
    print("Experiment finished.")
    for item in result["algorithms"].values():
        full = item["subsets"]["full_test_set"]
        conflict = item["subsets"]["conflict_combined"]
        print(f"  {item['title']}: accuracy {full['accuracy']:.4f}, macro F1 {full['macro_f1']:.4f}"
              f" | conflict accuracy {conflict['accuracy']:.4f}"
              f" | rules {item['explicit_rule_count']}, fallback {full['fallback_rate']:.4f}")
