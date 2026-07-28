import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

# Dataset create
data = {
    "TransactionAmount": [500, 700, 650, 800, 750, 600, 900, 850, 1000, 550, 100000, 120000],
    "TransactionTime":   [10,  11,  10,  12,  11,  10,  13,  12,  14,   9,      3,      2]
}

df = pd.DataFrame(data)

# Input features
X = df[["TransactionAmount", "TransactionTime"]]

# Isolation Forest model
model = IsolationForest(
    contamination=0.15,
    random_state=42
)

# Fit and predict
df["Anomaly"] = model.fit_predict(X)

print(df)

# Visualization
plt.scatter(df["TransactionAmount"], df["TransactionTime"], c=df["Anomaly"])
plt.xlabel("Transaction Amount")
plt.ylabel("Transaction Time")
plt.title("Anomaly Detection using Isolation Forest")
plt.show()