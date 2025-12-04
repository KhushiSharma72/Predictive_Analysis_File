import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

data=pd.read_csv("Prostate_cancer.csv")
print(data.head())

data=data.drop(columns=['id', 'Unnamed: 10'])

data["diagnosis_result"]=data["diagnosis_result"].map({'B':"Benign", "M":"Malignant"})

X=data.drop("diagnosis_result",axis=1)
Y=data['diagnosis_result']
sc=StandardScaler()
X_scaled=sc.fit_transform(X)

X_train, X_test, Y_train, Y_test=train_test_split(X_scaled, Y ,test_size=0.2,random_state=10,stratify=Y)
print(X_train)
model=GaussianNB()
model.fit(X_train, Y_train)
Y_pred=model.predict(X_test)
print("Model Accuracy:",round(accuracy_score(Y_test, Y_pred),3))
print("Confusion Matrix:\n",confusion_matrix(Y_test,Y_pred))
