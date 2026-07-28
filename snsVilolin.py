import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

plt.figure(figsize=(8, 5))
sns.violinplot(
    data=tips,
    x="day",
    y="total_bill",
    hue="sex",
    split=True
)
plt.title("Violin Plot: Total Bill Distribution by Day and Sex")
plt.xlabel("Day")
plt.ylabel("Total Bill")
plt.show()