import matplotlib.pyplot as plt

confusion_matrix = [
    [45, 5],
    [8, 42]
]

plt.imshow(confusion_matrix)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.show()