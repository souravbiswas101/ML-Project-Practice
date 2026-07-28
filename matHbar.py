import matplotlib.pyplot as plt

features = ["Study Hours", "Attendance", "Previous Result", "Assignment Score"]
importance = [0.40, 0.25, 0.22, 0.13]

plt.barh(features, importance)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()