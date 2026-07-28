import matplotlib.pyplot as plt

salary = [20000, 22000, 25000, 26000, 28000, 30000, 100000]

plt.boxplot(salary)
plt.title("Salary Outlier Detection")
plt.ylabel("Salary")
plt.show()