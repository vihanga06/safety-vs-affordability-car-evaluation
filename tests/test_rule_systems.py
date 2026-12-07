# Unit tests for data loading, the three rule-based classifiers and the metrics.
# Run with: python -m pytest -v

import sys
from pathlib import Path

import pandas as pd
import pytest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    ATTRIBUTE_NAMES,
    CLASS_LABELS,
    EXPECTED_CLASS_DISTRIBUTION,
    EXPECTED_TOTAL_ROWS,
    compute_conflict_masks,
    get_stratified_kfold_indices,
    get_stratified_split,
    load_car_dataset,
)
from src.metrics import confusion_matrix, score_predictions, wilson_interval
from src.rules_hierarchical import SafetyFirstHierarchicalClassifier
from src.rules_induction import (
    SeparateAndConquerRuleLearner,
    compute_laplace_score,
    select_best_grid_row,
    tune_induction_hyperparameters,
)
from src.rules_weighted import WeightedMultiAttributeClassifier, get_sensitivity_configurations


# Load the dataset once for the test module.
@pytest.fixture(scope="module")
def car_df():
    return load_car_dataset()


# Build the main seed-42 train/test split once for the module.
@pytest.fixture(scope="module")
def split(car_df):
    return get_stratified_split(car_df, test_size=0.20, random_seed=42)


# Fit default Algorithm 3 once on the seed-42 training split.
@pytest.fixture(scope="module")
def learner(split):
    return SeparateAndConquerRuleLearner().fit(split.X_train, split.y_train)


# Build a single car attribute dictionary for concise test inputs.
def car(buying, maint, doors, persons, lug_boot, safety):
    return dict(buying=buying, maint=maint, doors=doors, persons=persons,
                lug_boot=lug_boot, safety=safety)


# --- Dataset validation, conflict masks and stratified split tests ---

# Check row count, uniqueness and published UCI class counts.
def test_dataset_shape_and_classes(car_df):
    assert len(car_df) == EXPECTED_TOTAL_ROWS
    assert not car_df[ATTRIBUTE_NAMES].duplicated().any()
    assert car_df["class"].value_counts().to_dict() == EXPECTED_CLASS_DISTRIBUTION


# Check conflict subset sizes, disjointness and C2 ground truth.
def test_conflict_subsets(car_df):
    c1, c2, both = compute_conflict_masks(car_df)
    assert (c1.sum(), c2.sum(), both.sum()) == (144, 144, 288)
    assert not (c1 & c2).any()
    # every cheap-but-unsafe car is 'unacc' in the dataset labels
    assert (car_df.loc[c2, "class"] == "unacc").all()


# Check 80/20 split sizes, zero overlap and seed-42 test class counts.
def test_split_sizes_and_no_overlap(split):
    assert (len(split.train_df), len(split.test_df)) == (1382, 346)
    assert set(split.train_df.index).isdisjoint(split.test_df.index)
    assert split.y_test.value_counts().to_dict() == {"unacc": 242, "acc": 77, "good": 14, "vgood": 13}


# Check that repeating a split with the same seed gives identical test indices.
def test_split_is_reproducible(car_df):
    a = get_stratified_split(car_df, 0.2, 7)
    b = get_stratified_split(car_df, 0.2, 7)
    assert list(a.test_df.index) == list(b.test_df.index)


# --- Algorithm 1: safety-first hierarchical rule tests ---

# Check priority order for R1 safety veto, R4 vgood and R9 fallback.
def test_hierarchical_rule_order():
    clf = SafetyFirstHierarchicalClassifier()

    # low safety is vetoed by R1 even when all other attributes are ideal
    trace = clf.predict_record_with_trace(car("low", "low", "4", "more", "big", "low"))
    assert (trace.predicted_class, trace.rule_id) == ("unacc", "R1_SAFETY_VETO")

    trace = clf.predict_record_with_trace(car("low", "med", "4", "4", "big", "high"))
    assert (trace.predicted_class, trace.rule_id) == ("vgood", "R4_VGOOD_PEAK")

    # medium safety with high costs matches no explicit rule, so the fallback fires
    trace = clf.predict_record_with_trace(car("high", "high", "2", "4", "small", "med"))
    assert trace.predicted_class == "unacc" and trace.is_fallback


# Check that an unrecognised attribute triggers the invalid-input fallback.
def test_hierarchical_rejects_invalid_input():
    trace = SafetyFirstHierarchicalClassifier().predict_record_with_trace(
        car("cheap", "low", "4", "4", "big", "high"))
    assert trace.rule_id == "R0_INVALID_INPUT_FALLBACK"


# --- Algorithm 2: weighted multi-attribute scoring tests ---

# Check that low safety can still clear the acc threshold in Algorithm 2.
def test_weighted_score_lets_cheap_car_override_low_safety():
    # car 1590 in the paper: safety is 'low' yet the other five attributes sum to 0.634
    trace = WeightedMultiAttributeClassifier().predict_record_with_trace(
        car("low", "med", "4", "more", "big", "low"))
    assert trace.composite_score == pytest.approx(0.634)
    assert (trace.predicted_class, trace.rule_id) == ("acc", "W3_THRESHOLD_ACC")


# Check that invalid weights or non-increasing thresholds raise ValueError.
def test_weighted_rejects_bad_configuration():
    with pytest.raises(ValueError):
        WeightedMultiAttributeClassifier(weights={"safety": 0.5, "persons": 0.5})
    with pytest.raises(ValueError):
        WeightedMultiAttributeClassifier(thresholds={"acc": 0.8, "good": 0.7, "vgood": 0.9})


# Check that the weighted sensitivity helper returns five named setups.
def test_five_sensitivity_configurations():
    names = [c.config_name for c in get_sensitivity_configurations()]
    assert len(names) == 5 and "safety_dominant" in names


# --- Algorithm 3: separate-and-conquer induction tests ---

# Check the Laplace accuracy formula on boundary counts.
def test_laplace_estimate():
    assert compute_laplace_score(0, 0) == pytest.approx(0.5)
    assert compute_laplace_score(9, 9) == pytest.approx(10 / 11)


# Check that default Algorithm 3 learns 39 rules, key vetoes and 100% on seed-42 conflicts.
def test_induction_learns_veto_rules(learner, split):
    assert learner.explicit_rule_count == 39
    first_five = [r.condition_text for r in learner.rules_[:5]]
    assert "IF safety == 'low'" in first_five
    assert "IF persons == '2'" in first_five

    preds = learner.predict(split.X_test)
    mask = split.test_conflict_mask
    assert (preds[mask] == split.y_test[mask]).all()


# Check that calling predict before fit raises RuntimeError.
def test_induction_needs_fit_before_predict():
    with pytest.raises(RuntimeError):
        SeparateAndConquerRuleLearner().predict_record_with_trace(car("low", "low", "4", "4", "big", "high"))


# --- Metric and Wilson confidence interval tests ---

# Check accuracy, per-class scores and confusion matrix on four hand-checked rows.
def test_metrics_on_a_tiny_example():
    y_true = pd.Series(["unacc", "unacc", "acc", "good"])
    y_pred = pd.Series(["unacc", "acc", "acc", "unacc"])
    scores = score_predictions(y_true, y_pred, [False] * 4, 3, 4)

    assert scores["accuracy"] == pytest.approx(0.5)
    assert scores["per_class"]["unacc"]["precision"] == pytest.approx(0.5)
    assert scores["per_class"]["unacc"]["recall"] == pytest.approx(0.5)
    assert scores["per_class"]["acc"]["f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert scores["per_class"]["vgood"]["f1"] == 0.0
    assert confusion_matrix(y_true, y_pred).sum() == 4


# Check that the Wilson interval brackets the sample proportion and caps at 1.
def test_wilson_interval_contains_the_proportion():
    low, high = wilson_interval(30, 57)
    assert low < 30 / 57 < high
    assert wilson_interval(57, 57)[1] == pytest.approx(1.0)


# --- Seed-42 reproduction tests ---

# Check that seed-42 default accuracy, macro F1 and rule counts stay exact.
def test_seed_42_default_results_reproduce_exactly(split):
    expected = [
        (SafetyFirstHierarchicalClassifier(), 8, 0.849711, 0.576722),
        (WeightedMultiAttributeClassifier(), 4, 0.817919, 0.627922),
        (SeparateAndConquerRuleLearner().fit(split.X_train, split.y_train), 39, 0.875723, 0.672479),
    ]
    for system, exp_rules, exp_acc, exp_f1 in expected:
        traces = system.predict_with_trace(split.X_test)
        y_pred = pd.Series([t.predicted_class for t in traces], index=split.X_test.index)
        fallback = [bool(t.is_fallback) for t in traces]
        scores = score_predictions(
            split.y_test, y_pred, fallback,
            system.explicit_rule_count, system.total_rule_count,
        )
        assert system.explicit_rule_count == exp_rules
        assert scores["accuracy"] == pytest.approx(exp_acc, abs=1e-6)
        assert scores["macro_f1"] == pytest.approx(exp_f1, abs=1e-6)


# --- Conflict-focused metrics tests (false approvals and non-unacc recalls) ---

# Check false approvals and both non-unacc recalls on a seven-row mixed example.
def test_conflict_metrics_mixed_tiny_example():
    y_true = pd.Series(["unacc", "unacc", "unacc", "unacc", "acc", "acc", "good"])
    y_pred = pd.Series(["unacc", "unacc", "acc", "good", "acc", "good", "unacc"])
    scores = score_predictions(y_true, y_pred, [False] * len(y_true), 3, 4)

    assert scores["true_unacc_count"] == 4
    assert scores["false_approval_count"] == 2
    assert scores["false_approval_rate"] == pytest.approx(0.5)
    assert scores["non_unacc_count"] == 3
    assert scores["non_unacc_approved_count"] == 2
    assert scores["non_unacc_exact_correct_count"] == 1
    assert scores["non_unacc_approval_recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert scores["non_unacc_exact_recall"] == pytest.approx(1 / 3, abs=1e-6)


# Check that non-unacc recalls are None when every row is unacc (like C2).
def test_conflict_metrics_all_unacc_subset():
    y_true = pd.Series(["unacc", "unacc", "unacc"])
    y_pred = pd.Series(["unacc", "acc", "unacc"])
    scores = score_predictions(y_true, y_pred, [False] * 3, 2, 3)

    assert scores["true_unacc_count"] == 3
    assert scores["false_approval_count"] == 1
    assert scores["false_approval_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert scores["non_unacc_count"] == 0
    assert scores["non_unacc_approval_recall"] is None
    assert scores["non_unacc_exact_recall"] is None


# Check the zero-unacc edge case and the all-unacc majority baseline case.
def test_conflict_metrics_zero_unacc_and_majority_baseline():
    # Zero true unacc rows: false_approval_rate is None while non-unacc recalls are defined.
    scores_no_unacc = score_predictions(
        pd.Series(["acc", "good", "vgood"]),
        pd.Series(["good", "good", "unacc"]),
        [False] * 3, 2, 3,
    )
    assert scores_no_unacc["true_unacc_count"] == 0
    assert scores_no_unacc["false_approval_count"] == 0
    assert scores_no_unacc["false_approval_rate"] is None
    assert scores_no_unacc["non_unacc_approval_recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert scores_no_unacc["non_unacc_exact_recall"] == pytest.approx(1 / 3, abs=1e-6)

    # Constant-unacc baseline: zero false approvals, zero non-unacc recall.
    scores_maj = score_predictions(
        pd.Series(["unacc", "unacc", "unacc", "acc"]),
        pd.Series(["unacc", "unacc", "unacc", "unacc"]),
        [True] * 4, 0, 1,
    )
    assert scores_maj["false_approval_count"] == 0
    assert scores_maj["false_approval_rate"] == pytest.approx(0.0)
    assert scores_maj["non_unacc_approval_recall"] == pytest.approx(0.0)
    assert scores_maj["non_unacc_exact_recall"] == pytest.approx(0.0)


# --- Stratified k-fold CV and Algorithm 3 tuning tests ---

# Check that 5-fold CV partitions all training rows evenly and reproducibly.
def test_stratified_kfold_indices_balanced_and_reproducible(split):
    folds_a = get_stratified_kfold_indices(split.y_train, n_splits=5, random_seed=42)
    folds_b = get_stratified_kfold_indices(split.y_train, n_splits=5, random_seed=42)
    assert len(folds_a) == 5

    all_val = []
    fold_sizes = []
    per_class_counts = {c: [] for c in CLASS_LABELS}
    for (tr_a, val_a), (tr_b, val_b) in zip(folds_a, folds_b):
        assert list(tr_a) == list(tr_b)
        assert list(val_a) == list(val_b)
        assert set(tr_a).isdisjoint(set(val_a))
        assert len(tr_a) + len(val_a) == len(split.y_train)
        all_val.extend(val_a.tolist())
        fold_sizes.append(len(val_a))
        vc = split.y_train.iloc[val_a].value_counts()
        for c in CLASS_LABELS:
            per_class_counts[c].append(int(vc.get(c, 0)))

    assert sorted(all_val) == list(range(len(split.y_train)))
    assert max(fold_sizes) - min(fold_sizes) <= 1
    for counts in per_class_counts.values():
        assert max(counts) - min(counts) <= 1


# Check that CV tuning uses training rows only and repeats identically.
def test_tuning_never_touches_test_rows_and_is_reproducible(split, monkeypatch):
    seen_fit_indices = []
    seen_pred_indices = []
    orig_fit = SeparateAndConquerRuleLearner.fit
    orig_pred = SeparateAndConquerRuleLearner.predict_with_trace

    # Record every training and validation row index seen during tuning.
    def spy_fit(self, X_tr, y_tr):
        seen_fit_indices.append(set(X_tr.index))
        return orig_fit(self, X_tr, y_tr)

    def spy_pred(self, X_val):
        seen_pred_indices.append(set(X_val.index))
        return orig_pred(self, X_val)

    monkeypatch.setattr(SeparateAndConquerRuleLearner, "fit", spy_fit)
    monkeypatch.setattr(SeparateAndConquerRuleLearner, "predict_with_trace", spy_pred)

    small_grid = {
        "min_unacc_pos_coverage": (28,),
        "min_rule_precision": (0.85, 0.90),
        "min_pos_coverage": (2, 6),
        "enable_post_pruning": (True,),
    }
    res_a = tune_induction_hyperparameters(
        split.X_train, split.y_train, n_splits=5, cv_seed=42, param_grid=small_grid
    )
    res_b = tune_induction_hyperparameters(
        split.X_train, split.y_train, n_splits=5, cv_seed=42, param_grid=small_grid
    )

    train_idx = set(split.X_train.index)
    test_idx = set(split.X_test.index)
    assert len(seen_fit_indices) == 2 * (4 * 5 + 1)
    assert len(seen_pred_indices) == 2 * (4 * 5)
    for idx_set in seen_fit_indices + seen_pred_indices:
        assert idx_set.issubset(train_idx)
        assert idx_set.isdisjoint(test_idx)

    assert res_a["best_params"] == res_b["best_params"]
    assert res_a["grid_results"] == res_b["grid_results"]
    assert res_a["best_model"].get_rule_table() == res_b["best_model"].get_rule_table()


# Check that equal validation macro F1 breaks ties in favour of fewer rules.
def test_tuning_tie_break_prefers_fewer_rules():
    candidates = [
        {
            "min_unacc_pos_coverage": 15,
            "min_rule_precision": 0.80,
            "min_pos_coverage": 1,
            "enable_post_pruning": False,
            "mean_val_macro_f1": 0.750000,
            "mean_val_rule_count": 42.4,
        },
        {
            "min_unacc_pos_coverage": 28,
            "min_rule_precision": 0.85,
            "min_pos_coverage": 2,
            "enable_post_pruning": True,
            "mean_val_macro_f1": 0.750000,
            "mean_val_rule_count": 31.2,
        },
    ]
    winner = select_best_grid_row(candidates)
    assert winner["mean_val_rule_count"] == pytest.approx(31.2)
    assert winner["min_pos_coverage"] == 2


# Allow running the test file directly with python.
if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))
