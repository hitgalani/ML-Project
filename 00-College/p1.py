
# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report

# 1. Create dataset for 10 students
data1 = {
    'Study_Hours': [1, 2, 2, 4, 3, 5, 6, 7, 6, 3],
    'Attendance':  [50, 60, 80, 78, 85, 90, 82, 95, 70, 65],
    'Result': ['Fail', 'Fail', 'Fail', 'Pass', 'Pass','Pass', 'Pass', 'Pass', 'Pass', 'Fail']
        }
        
# 2. Create dataset for 10 students
# data2 = {
#     'CreditScore': ['High', 'High', 'High', 'High', 'Medium', 'Medium', 'Medium', 'Low', 'Low', 'Low'],
#     'IncomeLevel': ['High', 'High', 'Low', 'Low', 'High', 'Low', 'Low', 'High', 'High', 'Low'],
#     'Employment': ['Salaried', 'Self-Employed', 'Salaried', 'Self-Employed', 'Salaried', 'Salaried','Self-Employed', 'Salaried', 'Self-Employed', 'Self-Employed'],
#     'Approved': ['Yes', 'Yes', 'Yes', 'Yes', 'Yes','Yes', 'No', 'No', 'No', 'No']
#     }

print("Student Dataset:")
print(data1)

# print("Student Dataset:")
# print(data2)

# Independent variables (Features) & Dependent variable (Label) 
X = data1[['StudyHours', 'Attendance']]
y = data1['Result']

# Independent variables (Features) & Dependent variable (Label) 
# X = data2[['StudyHours', 'Attendance']]
# y = data2['Result']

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