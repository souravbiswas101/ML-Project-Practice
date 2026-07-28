import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    errorbar=None
)
plt.title("Bar Plot: Average Total Bill by Day")
plt.xlabel("Day")
plt.ylabel("Average Total Bill")
plt.show()