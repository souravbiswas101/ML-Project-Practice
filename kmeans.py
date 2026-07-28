import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Dataset
data = {
    "Income": [15, 16, 17, 18, 80, 85, 90, 95, 40, 42, 43, 45],
    "Spending": [39, 81, 6, 77, 5, 8, 90, 85, 45, 50, 48, 52]
}

df = pd.DataFrame(data)

# Input features
X = df[["Income", "Spending"]]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans model
model = KMeans(n_clusters=3, random_state=42)

# Model fit and prediction
df["Cluster"] = model.fit_predict(X_scaled)

print(df)

# Visualization
plt.scatter(df["Income"], df["Spending"], c=df["Cluster"])
plt.xlabel("Income")
plt.ylabel("Spending")
plt.title("Customer Segmentation using K-Means")
plt.show()