import numpy as np
import pandas as pd
data=pd.read_csv("Customer_data.csv")
print("Original data:\n",data)

'''data['age'].fillna(data['age'].mean(),inplace=True)
data['total_spent'].fillna(data['total_spent'].median(),inplace=True)

print("Data after handling missing values\n",data)



#Handling Outliers
Q1=data['total_spent'].quantile(0.25)
Q3=data['total_spent'].quantile(0.75)
IQR=Q3=Q1

lower_limit=Q1-1.5*IQR
upper_limit=Q3+1.5*IQR

outliers=data[(data['total_spent']<lower_limit) | (data['total_spent']>upper_limit)]
print("Outliers:\n", outliers)

#Data after removing outliers
clean_data=data[(data['total_spent']>lower_limit) & (data['total_spent']<upper_limit)]
print("Data after removing outliers:\n",clean_data)'''





