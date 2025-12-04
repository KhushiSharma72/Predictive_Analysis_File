import pandas as pd;
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix

wbcd=pd.read_csv("wise_bc_data.csv")
wbcd=wbcd.drop(wbcd.columns[0],axis=1)

#Check class distribution

