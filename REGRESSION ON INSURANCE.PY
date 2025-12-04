import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Load the dataset
dataset=pd.read_csv("insurance.csv")
print("First 5 rows of the dataset:\n",dataset.head(),"\n")
