import numpy as np

prices = np.array([100, 250, 300, 150, 500])

discount = prices * 0.10
final_prices = prices - discount

print("Original Prices:", prices)
print("Discount:", discount)
print("Final Prices:", final_prices)
print("Average Final Price:", np.mean(final_prices))
print("Highest Final Price:", np.max(final_prices))