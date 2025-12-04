import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import (accuracy_score,confusion_matrix,)

df=pd.read_csv("wisc_bc_data.csv")
print(df.head(10))
print("Dataset shape:",df.shape)



