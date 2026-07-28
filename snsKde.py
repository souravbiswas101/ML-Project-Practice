import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

plt.figure(figsize=(8, 5))
sns.kdeplot(
    data=tips,
    x="total_bill",
    fill=True
)
plt.title("KDE Plot: Total Bill Distribution")
plt.xlabel("Total Bill")
plt.ylabel("Density")
plt.show()