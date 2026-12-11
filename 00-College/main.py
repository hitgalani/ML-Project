import pandas as pd
import numpy as np
import matplotlib.pylab as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

# Load the dataset
df = pd.read_csv("data/Pass-Fail Data.csv")
print(df.head(10))
