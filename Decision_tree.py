import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix 

df=pd.read_csv("Cardiotocographic.csv")
print("Dataset shape:",df.shape)
print(df.head())

#Target column=NSP
X=df.drop("NSP",axis=1)
Y=df["NSP"]

print("\nClass distribution in NSP:")
print(Y.value_counts())

X_train, X_test, Y_train, Y_test=train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)

model=DecisionTreeClassifier(
    criterion="entropy", 
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, Y_train)

Y_pred=model.predict(X_test)
acc=accuracy_score(Y_test, Y_pred)
cm=confusion_matrix(Y_test, Y_pred)

print(f"Accuracy: {acc*100: .2f}%\n")
print("Confusion Matrix (rows=Actual, cols=Prediction):")
print(pd.DataFrame(cm, index=["Actual_1(Normal)","Actual_2(Suspect)","Actual_3(Pathologic)"],
      columns=["Pred_1(Normal)","Pred_2(Suspect)","Pred_3(Pathologic)"]))
plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=["Normal(1)","Suspect(2)","Pathologic(3)"],
    filled=True,
    rounded=True,
    fontsize=8
)
plt.title("Decision Tree Visualization")
plt.show()



