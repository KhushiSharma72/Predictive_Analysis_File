#It predict categorical outcome variables using logistic function
#It used sigmod fuunction to model a binary dependent variable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score

data=pd.read_csv("Prostate_cancer.csv")

data=data.drop(columns=['id', 'Unnamed: 10'])

le=LabelEncoder()
data['diagnosis_result']=le.fit_transform(data['diagnosis_result'])

X=data.drop(columns=['diagnosis_result'])
Y=data['diagnosis_result']

X_train, X_test, Y_train, Y_test=train_test_split(X, Y ,test_size=0.2,random_satae=10)
scaler=StandardScaler()

X_train=scaler.fit_transform(X_train)
X_test=scaler.tranform(X_test)

model=LogisticRegression()
model.fit(X_train, Y_train)

Y_pred=model.predict(X_test)
print("Model Accuracy:",round(accuracy_score(Y_test, Y_pred),3))
print("Confusion Matrix:\n",confusion_matrix(Y_test,Y_pred))

