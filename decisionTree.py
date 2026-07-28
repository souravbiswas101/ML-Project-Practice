import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Dataset
data = {
    "Weight": [150, 170, 120, 130, 200, 220, 160, 125, 210],
    "Size":   [7,   8,   6,   6,   10,  11,  7,   5,   10],
    "Color":  ["Red", "Red", "Orange", "Orange", "Yellow", "Yellow", "Red", "Orange", "Yellow"],
    "Fruit":  ["Apple", "Apple", "Orange", "Orange", "Mango", "Mango", "Apple", "Orange", "Mango"]
}

df = pd.DataFrame(data)

# Color text ke number a convert korte hobe
le = LabelEncoder()
df["Color"] = le.fit_transform(df["Color"])

# Input and output
X = df[["Weight", "Size", "Color"]]
y = df["Fruit"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Model train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# New fruit prediction
new_fruit = [[180, 9, le.transform(["Red"])[0]]]

prediction = model.predict(new_fruit)

print("Predicted Fruit:", prediction[0])