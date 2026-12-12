
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "demo.csv"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)
required_columns = {"StudyHours", "Attendance", "Result"}
missing_columns = sorted(required_columns - set(df.columns))
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")
if df.empty:
    raise ValueError(f"Dataset contains no student records: {DATA_PATH}")

for column in ("StudyHours", "Attendance"):
    df[column] = pd.to_numeric(df[column], errors="raise")
df["Result"] = df["Result"].astype("string").str.strip()
if df[list(required_columns)].isna().any().any():
    raise ValueError("Dataset contains missing feature or target values.")
if not set(df["Result"].unique()).issubset({"Fail", "Pass"}):
    raise ValueError("Result labels must be either 'Fail' or 'Pass'.")

# Independent and Dependent Variables
X = df[["StudyHours", "Attendance"]]
y = df["Result"]

# Create Decision Tree
model = DecisionTreeClassifier(
    criterion="entropy",
    random_state=42
)

# Train Model
model.fit(X, y)

# Display Decision Tree Rules
print(export_text(model, feature_names=["StudyHours", "Attendance"]))

# Predict New Student
new_student = pd.DataFrame({
    "StudyHours": [4],
    "Attendance": [80]
})

prediction = model.predict(new_student)

print("Predicted Result:", prediction[0])

# Visualize Decision Tree
plt.figure(figsize=(12, 6))

plot_tree(
    model,
    feature_names=["StudyHours", "Attendance"],
    class_names=model.classes_,
    filled=True
)

image_path = REPORT_DIR / "student_decision_tree.png"
plt.tight_layout()
plt.savefig(image_path, dpi=160, bbox_inches="tight")
print("Decision tree image saved to:", image_path)
plt.show()
