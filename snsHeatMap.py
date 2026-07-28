import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

numeric_data = tips.select_dtypes(include="number")
correlation = numeric_data.corr()

plt.figure(figsize=(8, 5))
sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f"
)
plt.title("Heatmap: Correlation Matrix")
plt.show()