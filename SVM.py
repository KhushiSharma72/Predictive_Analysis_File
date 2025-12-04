import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score

letters=pd.read_csv("letterdata.csv")
print(letters.head())
print(letters.info())

letters["letter"]=letters["letter"].astype("category")

letters_train=letters.iloc[:16000, :]
letters_test=letters.iloc[16000:20000, :]

X_train=letters_train.drop("letter", axis=1)
Y_train=letters_train["letter"]

X_test=letters_test.drop("letter", axis=1)
Y_test=letters_test["letter"]

# Linear SVM
linear_svm=SVC(kernel="linear")
linear_svm.fit(X_train, Y_train)

linear_predictions=linear_svm.predict(X_test)

print("\nLinear Kenrnel Results:")
print("Accuracy:", accuracy_score(Y_test, linear_predictions))

cm_linear=confusion_matrix(Y_test, linear_predictions)
print("Confusion Matrix:\n", cm_linear)

# RBF SVM(NON-LINEAR)
rbf_svm=SVC(kernel="rbf")
rbf_svm.fit(X_train, Y_train)
rbf_predictions=rbf_svm.predict(X_test)

print("\nRBF Kernel Results:")
print("Accuracy:", accuracy_score(Y_test, rbf_predictions))
cm_rbf=confusion_matrix(Y_test, rbf_predictions)
print("Confusion Matrix:\n", cm_rbf)

