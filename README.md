# Safety versus Affordability: three rule-based classifiers on the Car Evaluation dataset

Code for the rule-based AI experiment on the UCI Car Evaluation dataset. The research question is:

> How do hierarchical, weighted-scoring and data-induced rule-based systems differ in classification performance and decision behaviour when safety and affordability conflict?

Three rule-based systems are compared, together with two simple baselines. Algorithm 3 is also run with settings chosen by cross-validation inside the training split only.

| System | File | Idea |
| --- | --- | --- |
| Algorithm 1 | `src/rules_hierarchical.py` | hand-written ordered IF-THEN list, safety checked first |
| Algorithm 2 | `src/rules_weighted.py` | hand-written weights and thresholds, scores added up |
| Algorithm 3 | `src/rules_induction.py` | separate-and-conquer rule learner, trained on the training split |
| Baseline A | `src/evaluate.py` | always predicts the majority class (`unacc`) |
| Baseline B | `src/evaluate.py` | one rule on `safety` only |

The conflict cars are those where safety and cost disagree: C1 (safety high, buying and maint both high/vhigh) and C2 (safety low, buying and maint both low/med).

## Results on the main split (seed 42, 346 test cars)

| System | Rules | Accuracy | Macro F1 | Conflict accuracy | Conflict false approvals |
| --- | --- | --- | --- | --- | --- |
| Algorithm 1 | 8 | 85.0% | 0.577 | 89.5% | 11.5% |
| Algorithm 2 | 4 | 81.8% | 0.628 | 78.9% | 21.2% |
| Algorithm 3 | 39 | 87.6% | 0.672 | 100.0% | 0.0% |
| Algorithm 3 (tuned) | 44 | 96.5% | 0.824 | 100.0% | 0.0% |
| Baseline A | 0 | 69.9% | 0.206 | 91.2% | 0.0% |
| Baseline B | 2 | 67.6% | 0.311 | 59.6% | 44.2% |

A false approval is a car that should be rejected (`unacc`) but is predicted as acceptable. `results/seed_robustness.csv` repeats the comparison on 30 other splits.

## Folders

```text
data/      the UCI files (car.data is the one that is used)
src/       the code: data loading, metrics, the three algorithms, plots, experiment runner
tests/     pytest tests
results/   everything the experiment writes (tables, metrics JSON and figures)
```

## Running it

Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
python -m pytest              # 21 tests
python -m src.evaluate        # rewrites everything in results/
```

## References

Bohanec, M. (1997) *Car Evaluation* [Dataset]. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5JP48

Pedregosa, F. et al. (2011) ‘Scikit-learn: machine learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830.
