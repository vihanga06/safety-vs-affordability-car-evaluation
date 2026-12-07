# Loading, checking and splitting the UCI Car Evaluation dataset.
# The stratified split is implemented directly with numpy so the project only
# needs pandas, numpy and matplotlib (following the rounding approach used in
# scikit-learn's StratifiedShuffleSplit; Pedregosa et al., 2011).

import io
import math
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/19/car+evaluation.zip"

ATTRIBUTE_NAMES = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
TARGET_COLUMN = "class"
ALL_COLUMNS = ATTRIBUTE_NAMES + [TARGET_COLUMN]

# car.names writes v-high, 5-more and v-good with hyphens, but car.data uses
# vhigh, 5more and vgood without hyphens.
ALLOWED_ATTRIBUTE_VALUES = {
    "buying": ("vhigh", "high", "med", "low"),
    "maint": ("vhigh", "high", "med", "low"),
    "doors": ("2", "3", "4", "5more"),
    "persons": ("2", "4", "more"),
    "lug_boot": ("small", "med", "big"),
    "safety": ("low", "med", "high"),
}

CLASS_LABELS = ("unacc", "acc", "good", "vgood")
EXPECTED_CLASS_DISTRIBUTION = {"unacc": 1210, "acc": 384, "good": 69, "vgood": 65}
EXPECTED_TOTAL_ROWS = 1728

DEFAULT_RANDOM_SEED = 42
DEFAULT_TEST_SIZE = 0.20
DEFAULT_CV_SPLITS = 5
DEFAULT_CV_SEED = 42


# Container holding one train/test split and its test-set conflict masks.
@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    test_c1_mask: pd.Series
    test_c2_mask: pd.Series
    test_conflict_mask: pd.Series
    random_seed: int
    test_size: float


# Return the default local data directory inside the repository.
def default_data_dir():
    return Path(__file__).resolve().parent.parent / "data"


# Find car.data locally, in /kaggle/input if running on Kaggle, or download it from UCI.
def find_car_data(data_dir=None):
    folder = Path(data_dir) if data_dir is not None else default_data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / "car.data"
    if local.exists() and local.stat().st_size > 0:
        return local

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for candidate in kaggle_input.rglob("car.data"):
            return candidate

    with urllib.request.urlopen(UCI_ZIP_URL, timeout=20) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(folder)
    return local


# Check that the dataframe has all 1,728 rows, valid categories and the expected class counts.
def validate_car_dataframe(df):
    if list(df.columns) != ALL_COLUMNS:
        raise ValueError(f"Expected columns {ALL_COLUMNS}, got {list(df.columns)}")
    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    for column, allowed in ALLOWED_ATTRIBUTE_VALUES.items():
        unexpected = set(df[column].unique()) - set(allowed)
        if unexpected:
            raise ValueError(f"Column '{column}' has unexpected values: {sorted(unexpected)}")

    unexpected = set(df[TARGET_COLUMN].unique()) - set(CLASS_LABELS)
    if unexpected:
        raise ValueError(f"Unexpected class labels: {sorted(unexpected)}")

    if len(df) != EXPECTED_TOTAL_ROWS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_ROWS} rows, got {len(df)}")
    if df.duplicated().any():
        raise ValueError("Duplicate rows found.")
    if df[TARGET_COLUMN].value_counts().to_dict() != EXPECTED_CLASS_DISTRIBUTION:
        raise ValueError("Class counts differ from the published UCI distribution.")


# Load car.data as a validated string DataFrame.
def load_car_dataset(data_dir=None):
    path = find_car_data(data_dir)
    df = pd.read_csv(path, header=None, names=ALL_COLUMNS, dtype=str)
    validate_car_dataframe(df)
    return df


# Boolean masks for the two conflict groups and their union:
# C1 = safe but expensive (safety high, buying and maint both high/vhigh)
# C2 = cheap but unsafe (safety low, buying and maint both low/med)
def compute_conflict_masks(df):
    expensive = df["buying"].isin(["high", "vhigh"]) & df["maint"].isin(["high", "vhigh"])
    cheap = df["buying"].isin(["low", "med"]) & df["maint"].isin(["low", "med"])
    c1 = (df["safety"] == "high") & expensive
    c2 = (df["safety"] == "low") & cheap
    return c1, c2, c1 | c2


# Tag a single record as C1 (safe, expensive), C2 (cheap, unsafe) or non_conflict.
def conflict_regime_label(row):
    if row["safety"] == "high" and row["buying"] in ("high", "vhigh") and row["maint"] in ("high", "vhigh"):
        return "C1_safe_expensive"
    if row["safety"] == "low" and row["buying"] in ("low", "med") and row["maint"] in ("low", "med"):
        return "C2_unsafe_affordable"
    return "non_conflict"


# Divide n_draws across classes in proportion to class_counts, giving leftover rows
# to the classes with the largest fractional remainders.
def _split_counts(class_counts, n_draws, rng):
    exact = class_counts / class_counts.sum() * n_draws
    counts = np.floor(exact)
    missing = int(n_draws - counts.sum())
    if missing > 0:
        remainder = exact - counts
        for value in np.sort(np.unique(remainder))[::-1]:
            (tied,) = np.where(remainder == value)
            take = min(len(tied), missing)
            counts[rng.choice(tied, size=take, replace=False)] += 1
            missing -= take
            if missing == 0:
                break
    return counts.astype(int)


# Stratified 80/20 train/test split with conflict masks precomputed for the test set.
def get_stratified_split(df, test_size=DEFAULT_TEST_SIZE, random_seed=DEFAULT_RANDOM_SEED):
    n_total = len(df)
    n_test = math.ceil(test_size * n_total)
    n_train = n_total - n_test

    labels = df[TARGET_COLUMN].to_numpy()
    classes, encoded, class_counts = np.unique(labels, return_inverse=True, return_counts=True)
    rows_by_class = np.split(np.argsort(encoded, kind="stable"), np.cumsum(class_counts)[:-1])

    rng = np.random.RandomState(random_seed)
    train_counts = _split_counts(class_counts, n_train, rng)
    test_counts = _split_counts(class_counts - train_counts, n_test, rng)

    train_rows, test_rows = [], []
    for i in range(len(classes)):
        shuffled = rows_by_class[i].take(rng.permutation(class_counts[i]), mode="clip")
        train_rows.extend(shuffled[: train_counts[i]])
        test_rows.extend(shuffled[train_counts[i] : train_counts[i] + test_counts[i]])

    train_df = df.iloc[rng.permutation(train_rows)].copy()
    test_df = df.iloc[rng.permutation(test_rows)].copy()
    X_test = test_df[ATTRIBUTE_NAMES].copy()
    c1, c2, both = compute_conflict_masks(X_test)

    return DatasetSplit(
        train_df=train_df,
        test_df=test_df,
        X_train=train_df[ATTRIBUTE_NAMES].copy(),
        y_train=train_df[TARGET_COLUMN].copy(),
        X_test=X_test,
        y_test=test_df[TARGET_COLUMN].copy(),
        test_c1_mask=c1,
        test_c2_mask=c2,
        test_conflict_mask=both,
        random_seed=random_seed,
        test_size=test_size,
    )


# Split indices into k stratified folds using numpy so fold sizes and class counts stay balanced.
def get_stratified_kfold_indices(y, n_splits=DEFAULT_CV_SPLITS, random_seed=DEFAULT_CV_SEED):
    labels = np.asarray(y)
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}.")
    if len(labels) < n_splits:
        raise ValueError(f"Cannot split {len(labels)} samples into {n_splits} folds.")

    classes, encoded, class_counts = np.unique(labels, return_inverse=True, return_counts=True)
    rows_by_class = np.split(np.argsort(encoded, kind="stable"), np.cumsum(class_counts)[:-1])

    rng = np.random.RandomState(random_seed)
    fold_assignments = np.empty(len(labels), dtype=int)
    # Carry the remainder offset across classes so total fold sizes differ by at most one row.
    offset = 0
    for i in range(len(classes)):
        idx = rows_by_class[i].take(rng.permutation(class_counts[i]), mode="clip")
        fold_assignments[idx] = (np.arange(len(idx)) + offset) % n_splits
        offset = (offset + len(idx)) % n_splits

    folds = []
    for k in range(n_splits):
        val_pos = np.where(fold_assignments == k)[0]
        train_pos = np.where(fold_assignments != k)[0]
        folds.append((train_pos, val_pos))
    return folds


# Quick check: load the dataset and print the seed-42 split counts.
if __name__ == "__main__":
    df = load_car_dataset()
    split = get_stratified_split(df)
    print(f"Loaded {len(df)} car records. Class counts: {df[TARGET_COLUMN].value_counts().to_dict()}")
    print(f"Train split: {len(split.train_df)} rows | Test split: {len(split.test_df)} rows "
          f"(C1={int(split.test_c1_mask.sum())}, C2={int(split.test_c2_mask.sum())})")
