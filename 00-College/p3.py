import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

df = pd.read_csv('ML/data/students_result.csv')
X = df[['StudyHours', 'Attendance']]
y = df['Result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

full = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

pre1 = DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train)

pre2 = DecisionTreeClassifier(min_samples_leaf=10, random_state=42).fit(X_train, y_train)

post = DecisionTreeClassifier(ccp_alpha=0.01, random_state=42).fit(X_train, y_train)

models = {'Full Tree (No Pruning)': full,
 'Pre-Pruned (max_depth=3)': pre1,
 'Pre-Pruned (min_samples_leaf=10)': pre2,
 'Post-Pruned (ccp_alpha=0.01)': post}

print(f"{'Model':35s} {'Depth':>5s} {'Leaves':>6s} "f"{'Train Acc':>10s} {'Test Acc':>9s}")

for name, m in models.items():
 print(f"{name:35s} {m.get_depth():5d} {m.get_n_leaves():6d} "
 f"{m.score(X_train, y_train):10.3f} {m.score(X_test, y_test):9.3f}")
 
plt.figure()
plot_tree(full, feature_names=['Attendance', 'StudyHours'], class_names=full.classes_, filled=True)
plt.title("Full Tree (No Pruning)")

plt.figure()
plot_tree(pre1, feature_names=['Attendance', 'StudyHours'], class_names=pre1.classes_, filled=True)
plt.title("Pre-Pruned (max_depth=3)")

plt.figure()
plot_tree(pre2, feature_names=['Attendance', 'StudyHours'], class_names=pre2.classes_, filled=True)
plt.title("Pre-Pruned (min_samples_leaf=10)")

plt.figure()
plot_tree(post, feature_names=['Attendance', 'StudyHours'], class_names=post.classes_, filled=True)
plt.title("Post-Pruned (ccp_alpha=0.01)")

plt.show() 
