import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex"
)
plt.title("Box Plot: Total Bill by Day")
plt.xlabel("Day")
plt.ylabel("Total Bill")
plt.show()