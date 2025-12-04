import pandas as pd;
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

wbcd=pd.read_csv("wisc_bc_data.csv")
wbcd=wbcd.drop(wbcd.columns[0],axis=1)

#Check class distribution
print("Original diagnosis labels:\n",wbcd["diagnosis"].value_counts())

#Convert diagnosis B\M to BENIGN/MALIGNANT
wbcd["diagnosis"]=wbcd["diagnosis"].map({"B": "Benign", "M": "Malignant"})

print("\nDiagnosis percentage (%):")
percent =(wbcd["diagnosis"].value_counts() / len(wbcd))* 100
print(percent.round(1))