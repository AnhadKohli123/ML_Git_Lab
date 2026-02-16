import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[['size']]
y = data['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train Decision Tree
model = DecisionTreeRegressor()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Print accuracy
print("Decision Tree Accuracy:", r2_score(y_test, predictions))

