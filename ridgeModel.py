import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.linear_model import Ridge


data = {
    "Experience": [1, 2, 3, 4, 5, 6],
    "Salary": [25000, 30000, 40000, 50000, 60000, 70000]
}

df = pd.DataFrame(data)

X = df[["Experience"]]

y = df["Salary"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = Ridge(alpha=1.0)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("Prediction:", y_pred)
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))