import matplotlib.pyplot as plt

labels = ["Food", "Rent", "Transport", "Shopping"]
values = [30, 40, 10, 20]

plt.pie(values, labels=labels, autopct="%1.1f%%")
plt.title("Monthly Expense Share")
plt.show()