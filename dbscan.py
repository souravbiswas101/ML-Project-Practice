import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Dataset
data = {
    "Income": [15, 16, 17, 18, 80, 85, 90, 95, 40, 42, 43, 45, 150],
    "Spending": [39, 81, 6, 77, 5, 8, 90, 85, 45, 50, 48, 52, 200]
}

df = pd.DataFrame(data)

# Input features
X = df[["Income", "Spending"]]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# DBSCAN model
model = DBSCAN(eps=0.8, min_samples=2)

# Cluster prediction
df["Cluster"] = model.fit_predict(X_scaled)

print(df)

# Visualization
plt.scatter(df["Income"], df["Spending"], c=df["Cluster"])
plt.xlabel("Income")
plt.ylabel("Spending")
plt.title("Customer Segmentation using DBSCAN")
plt.show()
