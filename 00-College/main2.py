
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

# Load Student Dataset
df = pd.read_csv("data/demo.csv")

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

plt.show()
