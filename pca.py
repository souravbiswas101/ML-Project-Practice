import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Dataset load
iris = load_iris()

X = iris.data
y = iris.target

feature_names = iris.feature_names
target_names = iris.target_names

# DataFrame create
df = pd.DataFrame(X, columns=feature_names)

print("Original Data:")
print(df.head())

print("Original Shape:", X.shape)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA model
pca = PCA(n_components=2)

# PCA apply
X_pca = pca.fit_transform(X_scaled)

# PCA result DataFrame
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
pca_df["Target"] = y

print("PCA Data:")
print(pca_df.head())

print("PCA Shape:", X_pca.shape)

# Explained variance
print("Explained Variance Ratio:", pca.explained_variance_ratio_)

# Visualization
plt.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["Target"])
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA on Iris Dataset")
plt.show()