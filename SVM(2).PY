import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score

df=pd.read_csv("social.csv")
print(df.head())
print(df.info())

X=df.iloc[:, :-1].values
Y=df.iloc[:, -1].values

X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.25, random_state=0)

sc=StandardScaler()
X_train=sc.fit_transform(X_train)
X_test=sc.transform(X_test)

classifier=SVC(kernel="linear")
classifier.fit(X_train, Y_train)

y_pred=classifier.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(Y_test, y_pred))
print("Accuracy:", accuracy_score(Y_test, y_pred))

# Visualizing the Training set results
from matplotlib.colors import ListedColormap

def plot_boundary(X_set, Y_set, title):
    X1, X2=np.meshgrid(
        np.arange(X_set[:, 0].min() -1, X_set[:, 0].max() +1, step=0.01),
        np.arange(X_set[:, 1].min() -1, X_set[:, 1].max() +1, step=0.01)
    )

    Z=classifier.predict(np.array([X1.ravel(), X2.ravel()]).T)
    Z=Z.reshape(X1.shape)

    plt.contourf(X1, X2, Z, alpha=0.3, cmap=ListedColormap(('lightblue', 'lightcoral')))
    plt.scatter(X_set[:, 0], X_set[:, 1], c=Y_set, cmap=ListedColormap(('blue', 'red')))
    plt.title(title)
    plt.xlabel('Age')
    plt.ylabel('Estimated Salary')
    plt.show()

plot_boundary(X_train, Y_train, 'SVM (Training set)')
plot_boundary(X_test, Y_test, 'SVM (Test set)')

