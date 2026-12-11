import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# Load the dataset
df = pd.read_csv("data/Pass-Fail Data.csv")
print(df.head(10))

X = df[['study_hours_per_week', 'attendance_pct',"homework_pct", "midterm_score"]]
y = df['pass'] 

model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X, y)

print(export_text(model, feature_names=[X.columns[0], X.columns[1], X.columns[2], X.columns[3]]))

new_student = pd.DataFrame({'study_hours_per_week': [4], 'attendance_pct': [80], 'homework_pct': [70], 'midterm_score': [85]})
print("Predicted Result:", model.predict(new_student)[0])

# plt.figure(figsize=(12, 6))
# plot_tree(model, feature_names=[X.columns[0], X.columns[1], X.columns[2], X.columns[3]], class_names=model.classes_,
# filled=True)
# plt.show()

study_hours = df['study_hours_per_week'].mean()  # Example: using the mean study hours for prediction

if study_hours <= 5.5:
    result = 0
elif study_hours > 5.5:
    result = 1
else:
    result = -1  # Unreachable for an ordinary numeric value

print("Predicted Result:", result)
