import pandas as pd
from sklearn.linear_model import LinearRegression

data = pd.read_csv("dataset.csv")

X = data[['size']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

print("Model trained successfully")
