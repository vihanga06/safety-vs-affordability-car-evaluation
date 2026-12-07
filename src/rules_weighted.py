# Algorithm 2: weighted multi-attribute scoring (Keeney and Raiffa, 1993).
# Each attribute value has a utility between 0 and 1, multiplied by the
# attribute weight and summed. Fixed thresholds map the score to a class.

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import ATTRIBUTE_NAMES

DEFAULT_VALUE_UTILITIES = {
    "safety": {"low": 0.00, "med": 0.50, "high": 1.00},
    "buying": {"vhigh": 0.00, "high": 0.33, "med": 0.67, "low": 1.00},
    "maint": {"vhigh": 0.00, "high": 0.33, "med": 0.67, "low": 1.00},
    "persons": {"2": 0.00, "4": 0.75, "more": 1.00},
    "lug_boot": {"small": 0.00, "med": 0.50, "big": 1.00},
    "doors": {"2": 0.00, "3": 0.33, "4": 0.67, "5more": 1.00},
}

DEFAULT_WEIGHTS = {
    "safety": 0.30,
    "persons": 0.25,
    "buying": 0.15,
    "maint": 0.15,
    "lug_boot": 0.10,
    "doors": 0.05,
}

DEFAULT_THRESHOLDS = {"acc": 0.60, "good": 0.75, "vgood": 0.85}

# Small float tolerance so scores sitting right on a threshold do not drop a class.
EPSILON = 1e-9


# Record of the weighted score, per-attribute points and matched threshold rule for one car.
@dataclass
class WeightedRuleTrace:
    predicted_class: str
    rule_id: str
    composite_score: float
    attribute_contributions: dict
    rule_description: str
    is_fallback: bool


# Additive point-scoring classifier with fixed weights and thresholds.
class WeightedMultiAttributeClassifier:

    # Copy weights, thresholds and value utilities, then validate them.
    def __init__(self, weights=None, thresholds=None, value_utilities=None,
                 fallback_class="unacc", config_name="baseline_balanced"):
        self.config_name = config_name
        self.fallback_class = fallback_class
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
        source = value_utilities or DEFAULT_VALUE_UTILITIES
        self.value_utilities = {attr: dict(mapping) for attr, mapping in source.items()}
        self._check_configuration()

    # Check that weights cover all six attributes, sum to 1 and thresholds increase strictly.
    def _check_configuration(self):
        if set(self.weights) != set(ATTRIBUTE_NAMES):
            raise ValueError(f"Weights must cover exactly {ATTRIBUTE_NAMES}")
        if min(self.weights.values()) < 0:
            raise ValueError("Weights cannot be negative.")
        if abs(sum(self.weights.values()) - 1.0) > 1e-6:
            raise ValueError("Weights must sum to 1.")

        try:
            acc, good, vgood = (self.thresholds[k] for k in ("acc", "good", "vgood"))
        except KeyError:
            raise ValueError("Thresholds need 'acc', 'good' and 'vgood'.") from None
        if not 0 < acc < good < vgood <= 1:
            raise ValueError("Thresholds must satisfy 0 < acc < good < vgood <= 1.")

    # Four threshold bands map the composite score to the four classes.
    @property
    def explicit_rule_count(self):
        return 4

    # Four threshold bands plus the invalid-input fallback.
    @property
    def total_rule_count(self):
        return 5

    # Return (total_score, per_attribute_contributions), or (None, {}) if an input is invalid.
    def compute_score(self, record):
        contributions = {}
        for attr in ATTRIBUTE_NAMES:
            value = record.get(attr)
            if value not in self.value_utilities[attr]:
                return None, {}
            contributions[attr] = round(self.weights[attr] * self.value_utilities[attr][value], 6)
        return round(sum(contributions.values()), 6), contributions

    # Map the weighted utility score to a class using ordered threshold checks.
    def predict_record_with_trace(self, record):
        score, contributions = self.compute_score(record)
        if score is None:
            return WeightedRuleTrace(
                self.fallback_class, "W0_INVALID_INPUT_FALLBACK", 0.0, {},
                f"Invalid input -> {self.fallback_class}", True,
            )

        t = self.thresholds
        if score >= t["vgood"] - EPSILON:
            label, rule_id = "vgood", "W1_THRESHOLD_VGOOD"
            text = f"IF score ({score:.4f}) >= {t['vgood']:.2f} -> vgood"
        elif score >= t["good"] - EPSILON:
            label, rule_id = "good", "W2_THRESHOLD_GOOD"
            text = f"IF {t['good']:.2f} <= score ({score:.4f}) < {t['vgood']:.2f} -> good"
        elif score >= t["acc"] - EPSILON:
            label, rule_id = "acc", "W3_THRESHOLD_ACC"
            text = f"IF {t['acc']:.2f} <= score ({score:.4f}) < {t['good']:.2f} -> acc"
        else:
            label, rule_id = "unacc", "W4_THRESHOLD_UNACC"
            text = f"IF score ({score:.4f}) < {t['acc']:.2f} -> unacc"

        return WeightedRuleTrace(label, rule_id, score, contributions, text, False)

    # Score and classify every row in a DataFrame, returning one trace per car.
    def predict_with_trace(self, X):
        return [self.predict_record_with_trace(row) for row in X.to_dict(orient="records")]

    # Predict class labels for a DataFrame as a pandas Series.
    def predict(self, X):
        traces = self.predict_with_trace(X)
        return pd.Series([t.predicted_class for t in traces], index=X.index, name="pred_weighted")


# Five weight and threshold configurations used in the sensitivity analysis.
def get_sensitivity_configurations():
    safety_dominant = {"safety": 0.45, "persons": 0.25, "buying": 0.075,
                       "maint": 0.075, "lug_boot": 0.10, "doors": 0.05}
    affordability_dominant = {"safety": 0.15, "persons": 0.25, "buying": 0.225,
                              "maint": 0.225, "lug_boot": 0.10, "doors": 0.05}
    return [
        WeightedMultiAttributeClassifier(config_name="baseline_balanced"),
        WeightedMultiAttributeClassifier(config_name="safety_dominant", weights=safety_dominant),
        WeightedMultiAttributeClassifier(config_name="affordability_dominant",
                                         weights=affordability_dominant),
        WeightedMultiAttributeClassifier(config_name="stricter_thresholds",
                                         thresholds={"acc": 0.65, "good": 0.78, "vgood": 0.88}),
        WeightedMultiAttributeClassifier(config_name="lenient_thresholds",
                                         thresholds={"acc": 0.55, "good": 0.70, "vgood": 0.82}),
    ]


# Quick check on the seed-42 test split.
if __name__ == "__main__":
    from src.data_loader import get_stratified_split, load_car_dataset
    split = get_stratified_split(load_car_dataset())
    clf = WeightedMultiAttributeClassifier()
    preds = clf.predict(split.X_test)
    acc = (preds == split.y_test).mean()
    c_acc = (preds[split.test_conflict_mask] == split.y_test[split.test_conflict_mask]).mean()
    print(f"Algorithm 2 (Weighted Scoring): {clf.explicit_rule_count} threshold rules | "
          f"test accuracy = {acc:.4f} | conflict accuracy = {c_acc:.4f}")
