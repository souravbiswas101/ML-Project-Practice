import matplotlib.pyplot as plt

epoch = [1, 2, 3, 4, 5]
accuracy = [60, 68, 75, 80, 85]

plt.plot(epoch, accuracy)
plt.title("Model Accuracy Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.show()