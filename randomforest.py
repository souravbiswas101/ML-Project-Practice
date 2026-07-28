import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Dataset create
data = {
    "Weight": [150, 170, 120, 130, 200, 220, 160, 125, 210, 140, 230, 115],
    "Size":   [7,   8,   6,   6,   10,  11,  7,   5,   10,  6,   12,  5],
    "Color":  [
        "Red", "Red", "Orange", "Orange",
        "Yellow", "Yellow", "Red", "Orange",
        "Yellow", "Red", "Yellow", "Orange"
    ],
    "Fruit":  [
        "Apple", "Apple", "Orange", "Orange",
        "Mango", "Mango", "Apple", "Orange",
        "Mango", "Apple", "Mango", "Orange"
    ]
}

df = pd.DataFrame(data)

print(df)

# Text data ke number a convert korte hobe
le = LabelEncoder()
df["Color"] = le.fit_transform(df["Color"])

# Input and output
X = df[["Weight", "Size", "Color"]]
y = df["Fruit"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Model train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

# New fruit prediction
new_fruit = [[180, 9, le.transform(["Red"])[0]]]

prediction = model.predict(new_fruit)

print("Predicted Fruit:", prediction[0])