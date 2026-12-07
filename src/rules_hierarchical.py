# Algorithm 1: safety-first hierarchical decision list.
# Rules are checked in order from R1 to R8 and the first match wins.
# Any car that does not match R1-R8 falls through to R9 ('unacc').

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import ALLOWED_ATTRIBUTE_VALUES, ATTRIBUTE_NAMES


# One hand-written IF-THEN rule with its priority, target class and test function.
@dataclass
class Rule:
    rule_id: str
    priority: int
    target_class: str
    condition_text: str
    rationale: str
    test: object


# Record of the predicted class and which rule or fallback fired for one car.
@dataclass
class HierarchicalRuleTrace:
    predicted_class: str
    rule_id: str
    rule_priority: int
    rule_description: str
    is_fallback: bool


# Check that every required attribute holds a recognised car.data value.
def has_valid_attributes(record):
    return all(record.get(a) in ALLOWED_ATTRIBUTE_VALUES[a] for a in ATTRIBUTE_NAMES)


# Define the eight ordered rules R1-R8 from safety and seating vetoes down to medium-safety matches.
def _build_rules():
    cheap = {"low", "med"}
    return [
        Rule("R1_SAFETY_VETO", 1, "unacc",
             "IF safety == 'low'",
             "Reject any car with low safety, whatever its price or space.",
             lambda r: r["safety"] == "low"),
        Rule("R2_CAPACITY_VETO", 2, "unacc",
             "IF persons == '2'",
             "Reject two-seaters as too small for general use.",
             lambda r: r["persons"] == "2"),
        Rule("R3_EXTREME_COST_VETO", 3, "unacc",
             "IF buying == 'vhigh' AND maint == 'vhigh'",
             "Reject when purchase and maintenance cost are both at their maximum.",
             lambda r: r["buying"] == "vhigh" and r["maint"] == "vhigh"),
        Rule("R4_VGOOD_PEAK", 4, "vgood",
             "IF safety == 'high' AND buying IN {'low', 'med'} "
             "AND maint IN {'low', 'med'} AND lug_boot == 'big'",
             "High safety, low or medium running costs and a big boot.",
             lambda r: (r["safety"] == "high" and r["buying"] in cheap
                        and r["maint"] in cheap and r["lug_boot"] == "big")),
        Rule("R5_GOOD_SAFE_AFFORDABLE", 5, "good",
             "IF safety == 'high' AND buying IN {'low', 'med'} "
             "AND maint IN {'low', 'med'} AND lug_boot == 'med' "
             "AND doors IN {'4', '5more'}",
             "High safety, low or medium costs, medium boot and four or more doors.",
             lambda r: (r["safety"] == "high" and r["buying"] in cheap
                        and r["maint"] in cheap and r["lug_boot"] == "med"
                        and r["doors"] in {"4", "5more"})),
        Rule("R6_GOOD_MEDSAFE_LOWCOST", 6, "good",
             "IF safety == 'med' AND buying == 'low' AND maint == 'low' "
             "AND lug_boot IN {'med', 'big'} AND doors IN {'3', '4', '5more'}",
             "Medium safety is tolerated only with the cheapest costs and a practical body.",
             lambda r: (r["safety"] == "med" and r["buying"] == "low" and r["maint"] == "low"
                        and r["lug_boot"] in {"med", "big"}
                        and r["doors"] in {"3", "4", "5more"})),
        Rule("R7_ACC_HIGH_SAFETY", 7, "acc",
             "IF safety == 'high'",
             "Any remaining high-safety car (four or more seats) is acceptable.",
             lambda r: r["safety"] == "high"),
        Rule("R8_ACC_MED_SAFETY", 8, "acc",
             "IF safety == 'med' AND buying IN {'low', 'med', 'high'} "
             "AND maint IN {'low', 'med'} "
             "AND (lug_boot IN {'med', 'big'} OR doors IN {'4', '5more'})",
             "Medium safety is acceptable if maintenance is cheap and buying is not vhigh.",
             lambda r: (r["safety"] == "med" and r["buying"] in {"low", "med", "high"}
                        and r["maint"] in cheap
                        and (r["lug_boot"] in {"med", "big"} or r["doors"] in {"4", "5more"}))),
    ]


# Ordered decision list where safety is checked before capacity and cost.
class SafetyFirstHierarchicalClassifier:

    # Store the fallback label and build the ordered rule list.
    def __init__(self, fallback_class="unacc"):
        self.fallback_class = fallback_class
        self.rules = _build_rules()

    # Count of hand-written rules, excluding the default fallback.
    @property
    def explicit_rule_count(self):
        return len(self.rules)

    # Count of hand-written rules plus the default fallback.
    @property
    def total_rule_count(self):
        return len(self.rules) + 1

    # Evaluate rules R1-R8 in priority order and record which rule or fallback fired.
    def predict_record_with_trace(self, record):
        if not has_valid_attributes(record):
            return HierarchicalRuleTrace(
                self.fallback_class, "R0_INVALID_INPUT_FALLBACK", 0,
                "Fallback: missing or invalid attribute value", True,
            )

        for rule in self.rules:
            if rule.test(record):
                return HierarchicalRuleTrace(
                    rule.target_class, rule.rule_id, rule.priority,
                    f"{rule.condition_text} -> {rule.target_class}", False,
                )

        return HierarchicalRuleTrace(
            self.fallback_class, "R9_FALLBACK_UNACC", len(self.rules) + 1,
            f"ELSE (no rule R1-R8 matched) -> {self.fallback_class}", True,
        )

    # Predict every row in a DataFrame and return one trace per car.
    def predict_with_trace(self, X):
        return [self.predict_record_with_trace(row) for row in X.to_dict(orient="records")]

    # Predict class labels for a DataFrame as a pandas Series.
    def predict(self, X):
        traces = self.predict_with_trace(X)
        return pd.Series([t.predicted_class for t in traces], index=X.index, name="pred_hierarchical")

    # Export R1-R8 plus the default R9 fallback row for tabular reporting.
    def get_rule_table(self):
        table = [
            {
                "priority": r.priority,
                "rule_id": r.rule_id,
                "condition": r.condition_text,
                "target_class": r.target_class,
                "is_fallback": False,
                "rationale": r.rationale,
            }
            for r in self.rules
        ]
        table.append({
            "priority": len(self.rules) + 1,
            "rule_id": "R9_FALLBACK_UNACC",
            "condition": "ELSE (default fallback)",
            "target_class": self.fallback_class,
            "is_fallback": True,
            "rationale": "Default to 'unacc' if no explicit rule matches.",
        })
        return table


# Quick check on the seed-42 test split.
if __name__ == "__main__":
    from src.data_loader import get_stratified_split, load_car_dataset
    split = get_stratified_split(load_car_dataset())
    clf = SafetyFirstHierarchicalClassifier()
    preds = clf.predict(split.X_test)
    acc = (preds == split.y_test).mean()
    c_acc = (preds[split.test_conflict_mask] == split.y_test[split.test_conflict_mask]).mean()
    print(f"Algorithm 1 (Safety-First Hierarchy): {clf.explicit_rule_count} rules | "
          f"test accuracy = {acc:.4f} | conflict accuracy = {c_acc:.4f}")
