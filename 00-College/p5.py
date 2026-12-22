import pandas as pd 
import matplotlib.pyplot as plt 
 
from sklearn.ensemble import RandomForestClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
 
df = pd.read_csv('ML/data/customer_churn.csv') 
 
X = df[['Tenure', 'MonthlyCharges', 'SupportCalls']] 
y = df['Churn'] 
 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, 
random_state=42, stratify=y) 
 
# Create and train Random Forest model 
model = RandomForestClassifier(n_estimators=100, random_state=42) 
model.fit(X_train, y_train) 
 
y_pred = model.predict(X_test) # Predict customer churn 
 
# Evaluate the model 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
print("\nConfusion Matrix:") 
print(confusion_matrix(y_test, y_pred)) 
print("\nClassification Report:") 
print(classification_report(y_test, y_pred)) 
 
# Display feature importance 
importance = pd.DataFrame({'Feature': X.columns, 'Importance': 
model.feature_importances_}) 
 
print("\nFeature Importance:") 
print(importance.sort_values(by='Importance', ascending=False)) 
 
# Predict for a new customer 
new_customer = pd.DataFrame([[3, 900, 5]],columns=['Tenure', 'MonthlyCharges', 
'SupportCalls']) 
 
prediction = model.predict(new_customer) 
print("\nNew Customer Churn Prediction:", prediction[0]) 
 
# Display feature importance graph 
plt.bar(importance['Feature'], importance['Importance']) 
plt.xlabel("Features") 
plt.ylabel("Importance Score") 
plt.title("Customer Churn - Feature Importance") 
plt.show() 
 
