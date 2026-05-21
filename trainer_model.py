from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


# =====================================================
# 1. Project paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

DATA_PATH = DATA_DIR / "diabetes.csv"
MODEL_PATH = MODEL_DIR / "diabetes_model.pkl"
METRICS_PATH = OUTPUT_DIR / "model_metrics.csv"
REPORT_PATH = OUTPUT_DIR / "classification_report.txt"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. Columns
# =====================================================

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET_COLUMN = "Outcome"

ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


# =====================================================
# 3. Load and clean data
# =====================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"diabetes.csv not found!\n"
            f"Please keep your dataset here:\n{DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()

    return df


def clean_data(df):
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    df = df[required_columns].copy()

    for col in ZERO_AS_MISSING_COLUMNS:
        df[col] = df[col].replace(0, np.nan)

    return df


# =====================================================
# 4. Train model
# =====================================================

def train_model():
    print("Loading dataset...")
    df = load_data()

    print("Cleaning dataset...")
    df = clean_data(df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    print("Testing model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC Score": roc_auc_score(y_test, y_prob),
    }

    metrics_df = pd.DataFrame(
        {
            "Metric": list(metrics.keys()),
            "Score": list(metrics.values()),
        }
    )

    metrics_df.to_csv(METRICS_PATH, index=False)

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"],
        zero_division=0,
    )

    cm = confusion_matrix(y_test, y_pred)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("Diabetes Prediction Model Report\n")
        file.write("=" * 40)
        file.write("\n\n")
        file.write(report)
        file.write("\n\nConfusion Matrix:\n")
        file.write(str(cm))

    # Important:
    # Pickle file er vitore pandas DataFrame save korbo na.
    # Sudhu model and simple list save korbo.
    # Ete Streamlit loading error kom hobe.
    model_bundle = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("\nTraining completed successfully!")
    print(f"Model saved at: {MODEL_PATH}")
    print(f"Metrics saved at: {METRICS_PATH}")
    print(f"Report saved at: {REPORT_PATH}")

    print("\nModel Performance:")
    print(metrics_df)


if __name__ == "__main__":
    train_model()