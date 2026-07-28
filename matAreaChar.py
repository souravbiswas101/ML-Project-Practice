import matplotlib.pyplot as plt

month = [1, 2, 3, 4, 5]
sales = [100, 150, 180, 220, 300]

plt.fill_between(month, sales)
plt.title("Sales Growth Area Chart")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.show()