from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text


DATA_PATH = Path(__file__).resolve().parent / "data" / "Pass-Fail Data.csv"
FEATURE_COLUMNS = (
    "study_hours_per_week",
    "attendance_pct",
    "homework_pct",
    "midterm_score",
)
TARGET_COLUMN = "pass"

df = pd.read_csv(DATA_PATH)
required_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
missing_columns = sorted(required_columns - set(df.columns))
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")
if df.empty:
    raise ValueError(f"Dataset contains no student records: {DATA_PATH}")

X = df.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
y = pd.to_numeric(df[TARGET_COLUMN], errors="raise")
if X.isna().any().any() or y.isna().any():
    raise ValueError("Dataset contains missing feature or target values.")
if not set(y.unique()).issubset({0, 1}):
    raise ValueError("The pass target must contain only 0 (fail) and 1 (pass).")
if y.nunique() < 2:
    raise ValueError("The pass target must contain both classes to train a classifier.")

print(df.head(10))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)
model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

print("\nDecision tree rules:")
print(export_text(model, feature_names=list(FEATURE_COLUMNS)))
print("Held-out test accuracy:", f"{accuracy_score(y_test, model.predict(X_test)):.2%}")

new_student = pd.DataFrame(
    {
        "study_hours_per_week": [4],
        "attendance_pct": [80],
        "homework_pct": [70],
        "midterm_score": [85],
    }
)
prediction = int(model.predict(new_student)[0])
print("Decision tree prediction (1 = pass, 0 = fail):", prediction)

baseline_prediction = int(new_student["study_hours_per_week"].iloc[0] > 5.5)
print("Simple 5.5-hour threshold baseline for the same student:", baseline_prediction)
