import seaborn as sns
import matplotlib.pyplot as plt

tips = sns.load_dataset("tips")

plt.figure(figsize=(8, 5))
sns.countplot(
    data=tips,
    x="day",
    hue="sex"
)
plt.title("Count Plot: Number of Records by Day")
plt.xlabel("Day")
plt.ylabel("Count")
plt.show()