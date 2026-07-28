import seaborn as sns
import matplotlib.pyplot as plt

flights = sns.load_dataset("flights")

print(flights.head())

plt.figure(figsize=(10, 5))
sns.lineplot(
    data=flights,
    x="year",
    y="passengers",
    hue="month"
)
plt.title("Line Plot: Passengers Trend by Year")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.show()