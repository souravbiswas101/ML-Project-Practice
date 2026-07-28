import matplotlib.pyplot as plt

ages = [18, 20, 21, 22, 22, 23, 24, 25, 30, 35, 40]

plt.hist(ages, bins=5)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()