import matplotlib.pyplot as plt

epoch = [1, 2, 3, 4, 5]
accuracy = [60, 68, 75, 80, 85]
loss = [0.9, 0.7, 0.5, 0.4, 0.3]

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epoch, accuracy)
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.subplot(1, 2, 2)
plt.plot(epoch, loss)
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.show()