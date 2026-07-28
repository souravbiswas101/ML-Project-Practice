import matplotlib.pyplot as plt

x = [1, 2, 3, 4]
y = [20, 25, 30, 35]
error = [2, 3, 1, 4]

plt.errorbar(x, y, yerr=error, capsize=5)
plt.title("Error Bar Chart")
plt.xlabel("Experiment")
plt.ylabel("Result")
plt.show()