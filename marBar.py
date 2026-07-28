import matplotlib.pyplot as plt

models = ["Linear Regression", "Decision Tree", "Random Forest"]
accuracy = [75, 82, 90]

plt.bar(models, accuracy)
plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy (%)")
plt.show()