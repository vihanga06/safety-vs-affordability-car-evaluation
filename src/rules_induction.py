# Algorithm 3: separate-and-conquer rule induction (sequential covering).
# Learns rules from the training split only. For each target class, it grows a
# rule by greedily adding the attribute == value condition with the highest
# Laplace accuracy (p + 1) / (n + 2) (Clark and Boswell, 1991), removes the
# covered training rows, and repeats (Cendrowska, 1987; Fürnkranz, 1999).

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import (
    ALLOWED_ATTRIBUTE_VALUES,
    ATTRIBUTE_NAMES,
    DEFAULT_CV_SEED,
    DEFAULT_CV_SPLITS,
    get_stratified_kfold_indices,
)
from src.metrics import score_predictions
from src.rules_hierarchical import has_valid_attributes

TOLERANCE = 1e-9

# Fixed parameter grid used for 5-fold cross-validation inside the training split.
TUNING_GRID = {
    "min_unacc_pos_coverage": (15, 28, 40),
    "min_rule_precision": (0.80, 0.85, 0.90),
    "min_pos_coverage": (1, 2, 6),
    "enable_post_pruning": (True, False),
}

CV_FOLD_SIZE_NOTE = (
    "Each 5-fold CV fold trains on ~80% of the training rows (~1,105 vs 1,382 rows), "
    "so absolute row-count floors (min_pos_coverage and min_unacc_pos_coverage) act "
    "slightly differently during CV than in the final refit on 100% of the training split."
)


# Single equality check of the form attribute == value.
@dataclass
class LiteralCondition:
    attribute: str
    value: str

    # Return True when the car record has this attribute value.
    def matches(self, record):
        return record.get(self.attribute) == self.value

    # Format the condition as readable text.
    def to_string(self):
        return f"{self.attribute} == '{self.value}'"


# One learned conjunctive rule together with its training coverage and Laplace score.
@dataclass
class InducedRule:
    rule_id: str
    priority: int
    conditions: tuple
    target_class: str
    train_pos_covered: int
    train_total_covered: int
    train_precision: float
    laplace_score: float

    # Return True when a car matches every condition in the rule.
    def matches(self, record):
        return all(c.matches(record) for c in self.conditions)

    # Format the full IF ... AND ... rule premise.
    @property
    def condition_text(self):
        return "IF " + " AND ".join(c.to_string() for c in self.conditions)


# Record of the predicted class and which learned rule or fallback fired for one car.
@dataclass
class InductionRuleTrace:
    predicted_class: str
    rule_id: str
    rule_priority: int
    rule_description: str
    is_fallback: bool
    rule_laplace_score: float


# Laplace accuracy estimate (p + 1) / (n + 2).
def compute_laplace_score(pos_count, total_count):
    return (pos_count + 1.0) / (total_count + 2.0)


# Sequential-covering rule learner. Call fit(X_train, y_train) before predicting.
class SeparateAndConquerRuleLearner:

    # Store induction thresholds and initialise an unfitted rule list.
    def __init__(self, min_pos_coverage=2, min_unacc_pos_coverage=28,
                 min_rule_precision=0.85, max_conditions_per_rule=5,
                 enable_post_pruning=True):
        self.min_pos_coverage = min_pos_coverage
        self.min_unacc_pos_coverage = min_unacc_pos_coverage
        self.min_rule_precision = min_rule_precision
        self.max_conditions_per_rule = max_conditions_per_rule
        self.enable_post_pruning = enable_post_pruning

        self.rules_ = []
        self.fallback_class_ = "unacc"
        self.is_fitted_ = False

    # Count of learned rules, excluding the trailing default fallback.
    @property
    def explicit_rule_count(self):
        return len(self.rules_)

    # Count of learned rules plus the default fallback.
    @property
    def total_rule_count(self):
        return len(self.rules_) + 1

    # Learn Phase 1 'unacc' vetoes followed by minority-to-majority positive rules.
    def fit(self, X_train, y_train):
        if len(X_train) != len(y_train) or len(X_train) == 0:
            raise ValueError("X_train and y_train must be non-empty and the same length.")

        self.fallback_class_ = str(y_train.value_counts().index[0])
        self._labels = y_train.to_numpy()
        # Precompute a boolean mask for each (attribute, value) pair on the training set.
        self._tests = {
            (attr, value): X_train[attr].to_numpy() == value
            for attr in ATTRIBUTE_NAMES
            for value in ALLOWED_ATTRIBUTE_VALUES[attr]
        }

        pool = np.ones(len(X_train), dtype=bool)
        rules = []

        # Phase 1: learn high-coverage 100%-precision rules that veto 'unacc'.
        pool, new_rules = self._learn_class(
            pool, "unacc", min_pos=self.min_unacc_pos_coverage,
            min_precision=1.0, max_len=3, first_priority=1,
        )
        rules += new_rules

        # Phase 2: learn rules for the remaining classes from rarest to most common.
        for target in ("vgood", "good", "acc"):
            pool, new_rules = self._learn_class(
                pool, target, min_pos=self.min_pos_coverage,
                min_precision=self.min_rule_precision,
                max_len=self.max_conditions_per_rule,
                first_priority=len(rules) + 1,
            )
            rules += new_rules

        self.rules_ = rules
        self.is_fitted_ = True
        return self

    # Return a boolean mask of uncovered training rows matching every literal condition.
    def _covered(self, pool, conditions):
        mask = pool.copy()
        for c in conditions:
            mask &= self._tests[(c.attribute, c.value)]
        return mask

    # Learn rules for one target class and return the remaining uncovered pool and rules.
    def _learn_class(self, pool, target, min_pos, min_precision, max_len, first_priority):
        is_target = self._labels == target
        pool = pool.copy()
        rules = []
        priority = first_priority

        while int((pool & is_target).sum()) >= min_pos:
            conditions = self._grow_rule(pool, is_target, min_pos, max_len)
            if not conditions:
                break
            if self.enable_post_pruning and len(conditions) > 1:
                conditions = self._prune_rule(pool, is_target, conditions, min_precision)

            covered = self._covered(pool, conditions)
            total = int(covered.sum())
            positives = int((covered & is_target).sum())
            if total == 0 or positives < min_pos:
                break
            precision = positives / total
            if precision < min_precision - TOLERANCE:
                break

            rules.append(InducedRule(
                rule_id=f"I{priority}_{target.upper()}",
                priority=priority,
                conditions=tuple(conditions),
                target_class=target,
                train_pos_covered=positives,
                train_total_covered=total,
                train_precision=round(precision, 6),
                laplace_score=round(compute_laplace_score(positives, total), 6),
            ))
            priority += 1
            pool &= ~covered

        return pool, rules

    # Greedily add the best attribute == value test until Laplace stops improving.
    def _grow_rule(self, pool, is_target, min_pos, max_len):
        conditions = []
        used = set()
        current = pool
        best_so_far = -1.0

        while len(conditions) < max_len:
            best = None
            for attr in ATTRIBUTE_NAMES:
                if attr in used:
                    continue
                for value in ALLOWED_ATTRIBUTE_VALUES[attr]:
                    inside = current & self._tests[(attr, value)]
                    total = int(inside.sum())
                    if total == 0:
                        continue
                    positives = int((inside & is_target).sum())
                    if positives < min_pos:
                        continue
                    laplace = compute_laplace_score(positives, total)
                    precision = positives / total

                    # Prefer higher Laplace score; break ties by more positive rows, then higher precision.
                    if best is None or laplace > best[0] + TOLERANCE:
                        better = True
                    elif abs(laplace - best[0]) <= TOLERANCE:
                        better = positives > best[1] or (positives == best[1] and precision > best[2])
                    else:
                        better = False
                    if better:
                        best = (laplace, positives, precision, attr, value)

            if best is None:
                break
            laplace, _, precision, attr, value = best
            if conditions and laplace <= best_so_far + TOLERANCE:
                break

            conditions.append(LiteralCondition(attr, value))
            used.add(attr)
            best_so_far = laplace
            current = current & self._tests[(attr, value)]
            if abs(precision - 1.0) < TOLERANCE:
                break
        return conditions

    # Drop the last condition if doing so does not reduce the Laplace score.
    def _prune_rule(self, pool, is_target, conditions, min_precision):
        kept = list(conditions)
        while len(kept) > 1:
            full = self._covered(pool, kept)
            full_laplace = compute_laplace_score(int((full & is_target).sum()), int(full.sum()))

            shorter = self._covered(pool, kept[:-1])
            n = int(shorter.sum())
            if n == 0:
                break
            p = int((shorter & is_target).sum())
            if p / n >= min_precision - TOLERANCE and compute_laplace_score(p, n) >= full_laplace - TOLERANCE:
                kept = kept[:-1]
            else:
                break
        return kept

    # Match induced rules in priority order and return the winning rule trace or fallback.
    def predict_record_with_trace(self, record):
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before predict().")

        if not has_valid_attributes(record):
            return InductionRuleTrace(
                self.fallback_class_, "I0_INVALID_INPUT_FALLBACK", 0,
                f"Invalid input -> {self.fallback_class_}", True, 0.0,
            )

        for rule in self.rules_:
            if rule.matches(record):
                description = (
                    f"{rule.condition_text} -> {rule.target_class} "
                    f"[train_cov={rule.train_pos_covered}/{rule.train_total_covered}, "
                    f"laplace={rule.laplace_score:.3f}]"
                )
                return InductionRuleTrace(
                    rule.target_class, rule.rule_id, rule.priority, description,
                    False, rule.laplace_score,
                )

        return InductionRuleTrace(
            self.fallback_class_, "I_FALLBACK_DEFAULT", len(self.rules_) + 1,
            f"ELSE (no induced rule matched) -> {self.fallback_class_}", True, 0.0,
        )

    # Predict every row in a DataFrame and return one trace per car.
    def predict_with_trace(self, X):
        return [self.predict_record_with_trace(row) for row in X.to_dict(orient="records")]

    # Predict class labels for a DataFrame as a pandas Series.
    def predict(self, X):
        traces = self.predict_with_trace(X)
        return pd.Series([t.predicted_class for t in traces], index=X.index, name="pred_induction")

    # Export all induced rules and the trailing default fallback as serialisable rows.
    def get_rule_table(self):
        table = [
            {
                "priority": r.priority,
                "rule_id": r.rule_id,
                "condition": r.condition_text,
                "num_literals": len(r.conditions),
                "target_class": r.target_class,
                "train_pos_covered": r.train_pos_covered,
                "train_total_covered": r.train_total_covered,
                "train_precision": r.train_precision,
                "laplace_score": r.laplace_score,
                "is_fallback": False,
            }
            for r in self.rules_
        ]
        table.append({
            "priority": len(self.rules_) + 1,
            "rule_id": "I_FALLBACK_DEFAULT",
            "condition": "ELSE (default fallback)",
            "num_literals": 0,
            "target_class": self.fallback_class_,
            "train_pos_covered": 0,
            "train_total_covered": 0,
            "train_precision": 0.0,
            "laplace_score": 0.0,
            "is_fallback": True,
        })
        return table


# Rank grid rows by highest mean validation macro F1, breaking ties by fewest mean rules.
# If two settings still tie identically, prefer pruning on and higher coverage/precision floors.
def grid_sort_key(row):
    return (
        -round(float(row["mean_val_macro_f1"]), 9),
        round(float(row["mean_val_rule_count"]), 9),
        0 if bool(row["enable_post_pruning"]) else 1,
        -int(row["min_pos_coverage"]),
        -round(float(row["min_rule_precision"]), 9),
        -int(row["min_unacc_pos_coverage"]),
    )


# Return the top-ranked row from a list of cross-validation grid results.
def select_best_grid_row(grid_rows):
    if not grid_rows:
        raise ValueError("grid_rows must be non-empty.")
    return min(grid_rows, key=grid_sort_key)


# Choose Algorithm 3 settings by stratified k-fold CV inside the training split only,
# then refit once on the full training split with the winning settings.
def tune_induction_hyperparameters(
    X_train,
    y_train,
    n_splits=DEFAULT_CV_SPLITS,
    cv_seed=DEFAULT_CV_SEED,
    param_grid=None,
):
    if len(X_train) != len(y_train) or len(X_train) == 0:
        raise ValueError("X_train and y_train must be non-empty and the same length.")

    # Each 5-fold CV fold trains on about 80% of the training rows (~1,105 vs 1,382),
    # so row-count floors act slightly differently in CV than in the full-training refit.
    grid = dict(param_grid or TUNING_GRID)
    folds = get_stratified_kfold_indices(y_train, n_splits=n_splits, random_seed=cv_seed)

    combos = list(itertools.product(
        grid["min_unacc_pos_coverage"],
        grid["min_rule_precision"],
        grid["min_pos_coverage"],
        grid["enable_post_pruning"],
    ))

    grid_rows = []
    for min_unacc, min_prec, min_pos, prune in combos:
        fold_f1s, fold_accs, fold_rules = [], [], []
        for tr_pos, val_pos in folds:
            X_tr = X_train.iloc[tr_pos]
            y_tr = y_train.iloc[tr_pos]
            X_val = X_train.iloc[val_pos]
            y_val = y_train.iloc[val_pos]

            learner = SeparateAndConquerRuleLearner(
                min_pos_coverage=int(min_pos),
                min_unacc_pos_coverage=int(min_unacc),
                min_rule_precision=float(min_prec),
                enable_post_pruning=bool(prune),
            ).fit(X_tr, y_tr)
            traces = learner.predict_with_trace(X_val)
            y_pred = pd.Series([t.predicted_class for t in traces], index=X_val.index)
            fallback = [bool(t.is_fallback) for t in traces]
            scores = score_predictions(
                y_val, y_pred, fallback,
                learner.explicit_rule_count, learner.total_rule_count,
            )
            fold_f1s.append(scores["macro_f1"])
            fold_accs.append(scores["accuracy"])
            fold_rules.append(learner.explicit_rule_count)

        grid_rows.append({
            "min_unacc_pos_coverage": int(min_unacc),
            "min_rule_precision": float(min_prec),
            "min_pos_coverage": int(min_pos),
            "enable_post_pruning": bool(prune),
            "mean_val_macro_f1": round(float(np.mean(fold_f1s)), 6),
            "sd_val_macro_f1": round(float(np.std(fold_f1s, ddof=1)) if len(fold_f1s) > 1 else 0.0, 6),
            "mean_val_accuracy": round(float(np.mean(fold_accs)), 6),
            "mean_val_rule_count": round(float(np.mean(fold_rules)), 6),
            "sd_val_rule_count": round(float(np.std(fold_rules, ddof=1)) if len(fold_rules) > 1 else 0.0, 6),
        })

    ranked = sorted(grid_rows, key=grid_sort_key)
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
        row["selected"] = rank == 1

    best_row = ranked[0]
    best_params = {
        "min_unacc_pos_coverage": int(best_row["min_unacc_pos_coverage"]),
        "min_rule_precision": float(best_row["min_rule_precision"]),
        "min_pos_coverage": int(best_row["min_pos_coverage"]),
        "enable_post_pruning": bool(best_row["enable_post_pruning"]),
    }
    best_model = SeparateAndConquerRuleLearner(**best_params).fit(X_train, y_train)

    return {
        "best_model": best_model,
        "best_params": best_params,
        "best_cv_row": dict(best_row),
        "grid_results": ranked,
        "n_splits": int(n_splits),
        "cv_seed": int(cv_seed),
        "cv_fold_size_note": CV_FOLD_SIZE_NOTE,
    }


# Quick check on the seed-42 test split.
if __name__ == "__main__":
    from src.data_loader import get_stratified_split, load_car_dataset
    split = get_stratified_split(load_car_dataset())
    learner = SeparateAndConquerRuleLearner().fit(split.X_train, split.y_train)
    preds = learner.predict(split.X_test)
    acc = (preds == split.y_test).mean()
    c_acc = (preds[split.test_conflict_mask] == split.y_test[split.test_conflict_mask]).mean()
    print(f"Algorithm 3 (Separate-and-Conquer Induction): {learner.explicit_rule_count} learned rules | "
          f"test accuracy = {acc:.4f} | conflict accuracy = {c_acc:.4f}")
