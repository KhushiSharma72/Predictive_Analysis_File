import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

#Load dataset
dataset=pd.read_csv("Position_Salaries.csv")
X=dataset[['Level']].values #Predictor
Y=dataset['Salary'].values #Response

#Linear Regression 
lin_reg=LinearRegression()
lin_reg.fit(X,Y)


#Plot Linear Regression
plt.scatter(X,Y,color='red')
plt.plot(X,lin_reg.predict(X),color='blue')
plt.title("Linear Regression")
plt.xlabel("Level")
plt.ylabel("Salary")
plt.show()

#Ploynomail Regression
poly=PolynomialFeatures(degree=5)
X_poly=poly.fit_transform(X)
ploy_reg=LinearRegression()
ploy_reg.fit(X_poly,Y)

#Plot Polynomial Regression
plt.scatter(X,Y,color='red')
plt.plot(X,ploy_reg.predict(X_poly),color='blue')
plt.title('Polynomial Regression')
plt.xlabel("Level")
plt.ylabel("Salary")
plt.show()

