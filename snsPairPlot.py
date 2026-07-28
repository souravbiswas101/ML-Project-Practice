import seaborn as sns
import matplotlib.pyplot as plt

iris = sns.load_dataset("iris")

print(iris.head())

sns.pairplot(
    data=iris,
    hue="species"
)
plt.show()