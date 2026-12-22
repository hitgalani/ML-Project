import pandas as pd 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.metrics import accuracy_score 
import matplotlib.pyplot as plt
 
df = pd.read_csv("ML/data/students_result.csv") 
X = df[['StudyHours', 'Attendance']] 
y = df['Result'] 

model = RandomForestClassifier(n_estimators=100, criterion='gini', random_state=42).fit(X,y) 

y_pred = model.predict(X) 
print("Accuracy:", accuracy_score(y, y_pred)) 

importance = model.feature_importances_ 
 
print("\nFeature Importance:") 
for feature, value in zip(X.columns, importance): 
    print(feature, ":", round(value, 3)) 

plt.bar(X.columns, importance) 
plt.xlabel("Features") 
plt.ylabel("Importance") 
plt.title("Random Forest - Feature Importance") 
plt.show()