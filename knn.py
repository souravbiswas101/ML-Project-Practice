import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset create
data = {
    "Weight": [150, 170, 120, 130, 200, 220, 160, 125, 210],
    "Size":   [7,   8,   6,   6,   10,  11,  7,   5,   10],
    "Fruit":  ["Apple", "Apple", "Orange", "Orange", "Mango", "Mango", "Apple", "Orange", "Mango"]
}

df = pd.DataFrame(data)

print(df)

# Input feature and target separate
X = df[["Weight", "Size"]]
y = df["Fruit"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# KNN model create
model = KNeighborsClassifier(n_neighbors=3)

# Model train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Classification report
print(classification_report(y_test, y_pred))

# Confusion matrix
print(confusion_matrix(y_test, y_pred))

# New fruit prediction
new_fruit = [[180, 9]]

prediction = model.predict(new_fruit)

print("Predicted Fruit:", prediction[0])