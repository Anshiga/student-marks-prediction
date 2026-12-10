import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("students.csv")

X = data[["hours"]]
y = data["marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test)) 

predictions = model.predict(X_test)

print("\nHours:", X_test["hours"].tolist())
print("Actual marks:", y_test.tolist())
print("Predicted marks:", predictions.round(1).tolist())

hours = float(input("\nEnter study hours: "))
new_data = pd.DataFrame({"hours": [hours]})
result = model.predict(new_data)[0]
result = min(max(result, 0), 100)
print("Predicted marks:", round(result, 1))
from sklearn.metrics import mean_absolute_error, r2_score

print("\nMAE:", round(mean_absolute_error(y_test, predictions), 2))
print("R2 score:", round(r2_score(y_test, predictions), 3))