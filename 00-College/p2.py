#Python program to apply decision tree algorithm on dataset
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

# Dataset: 10 students
data = {
 'StudyHours': [1, 2, 2, 4, 3, 5, 6, 7, 6, 3],
 'Attendance': [50, 60, 80, 78, 85, 90, 82, 95, 70, 65],
 'Result': ['Fail', 'Fail', 'Fail', 'Pass', 'Pass',
 'Pass', 'Pass', 'Pass', 'Pass', 'Fail']
}
df = pd.DataFrame(data)

# Independent variables (Features) & Dependent variable (Label)
X = df[['StudyHours', 'Attendance']]
y = df['Result']

# Create & Train Decision Tree (criterion = 'entropy' or 'gini')
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X, y)

# Display the rules learned by the tree
print(export_text(model, feature_names=['StudyHours', 'Attendance']))

# Predict result for a new student
new_student = pd.DataFrame({'StudyHours': [4], 'Attendance': [80]})
print("Predicted Result:", model.predict(new_student)[0])
# Visualize Decision Tree
plt.figure(figsize=(12, 6))
plot_tree(model, feature_names=['Attendance', 'StudyHours'], class_names=model.classes_,
filled=True)
plt.show() 
