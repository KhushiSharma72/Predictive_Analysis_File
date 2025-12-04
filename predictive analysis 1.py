import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
#Load Dataset
data=pd.read_csv("Data.csv")
print("Original data:\n",data)

#Handling Missing Data
#Filling missing Age with mean
data['Age'].fillna(data['Age'].mean(), inplace=True)

#Fill missing Salary with median
data['Salary'].fillna(data['Salary'].median(),inplace=True)

print("\nData after handling missing values:\n",data)

#Encoding Categorical Data
#Encode Gender (Ordinal, Male=1,Female=0)
le_gender = LabelEncoder()
data['Gender']=le_gender.fit_transform(data['Gender'])

#Encode Purchased (Yes=1,No=0)
le_purchase =LabelEncoder()
data['Purchased']=le_purchase.fit_transform(data['Purchased'])

#One-Hot Encode Country (Non-Ordinal)
data=pd.get_dummies(data,columns=['Country'])
print("\nData after encoding categorical variables:\n",data)

#Handling Outliers
#Using IQR method on Salary
#Find Q1,Q3 AND IQR
Q1=data['Salary'].quantile(0.25)
Q3=data['Salary'].quantile(0.75)
IQR=Q3-Q1

#Define lower and upper limits
lower_limit=Q1-1.5*IQR
upper_limit = Q3 + 1.5 * IQR 

#Finf outliers
outliers=data[(data['Salary']<lower_limit) | (data['Salary']>upper_limit)]

print("Outliers:\n",outliers)

#Remove Outliers
clean_data=data[(data['Salary']>=lower_limit) & (data['Salary']<=upper_limit)]
print("\nData after removing outliers:\n", clean_data)


#Splitting Data into Training and Testing Sets
X=data.drop('Purchased',axis=1)
Y=data['Purchased']

X_train, X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=1)

print("\nTraining Features:\n",X_train)
print("\nTest Features:\n",X_test)
print("\nTraining Label:\n",Y_train)
print("\nTest Labels:\n",Y_test)




