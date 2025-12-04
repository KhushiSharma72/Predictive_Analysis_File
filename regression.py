import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

dataset=pd.read_csv('data2.csv')
print("First 5 Rows:\n",dataset.head(),"\n")
print("Dataset info:\n")
print(dataset.info(),"\n")

categorical_cols=dataset.select_dtypes(include='object').columns
le=LabelEncoder()
for col in categorical_cols:
    dataset[col]=le.fit_transform(dataset[col])

X=dataset.drop('Profit',axis=1)
Y=dataset['Profit']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2)
print("Data split into training and testing sets.\n")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Features scaled.\n")

regressor = LinearRegression()
regressor.fit(X_train_scaled, Y_train)
print("Model trained successfully.\n")

y_pred = regressor.predict(X_test_scaled)
print("Predicted values:\n", y_pred[:])

plt.figure(figsize=(8, 6))
plt.scatter(Y_test, y_pred, color='blue')
plt.plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], color='red', linewidth=2, label='Ideal Fit Line')
plt.title("Actual vs Predicted Profit")
plt.xlabel("Actual Profit")
plt.ylabel("Predicted Profit")
plt.legend()
plt.grid(True)
plt.show()

from sklearn.metrics import mean_absolute_error, mean_squared_error,r2score
mae = mean_absolute_error(Y_test, y_pred)
mse = mean_squared_error(Y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2score(Y_test, y_pred)

print("Model Evaluation Metrics:")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"R-squared (R²) Score: {r2:.3f}")


