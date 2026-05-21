from pathlib import Path
import joblib
import pandas as pd
import streamlit as st


# =====================================================
# 1. Project paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "diabetes_model.pkl"
METRICS_PATH = BASE_DIR / "outputs" / "model_metrics.csv"
REPORT_PATH = BASE_DIR / "outputs" / "classification_report.txt"


# =====================================================
# 2. Page setup
# =====================================================

st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="centered",
)

st.title("🩺 Diabetes Prediction App")

st.write(
    "This is a beginner-friendly machine learning project. "
    "The app predicts diabetes risk based on patient health measurements."
)

st.warning(
    "This app is for educational purposes only. It is not a medical diagnosis tool."
)


# =====================================================
# 3. Load model
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.write("First train the model using:")
    st.code("python trainer_model.py")
    st.stop()


try:
    model_bundle = load_model()

    model = model_bundle["model"]
    feature_columns = model_bundle["feature_columns"]

except Exception as error:
    st.error("Model loading failed!")
    st.write("This usually happens because the old model file was saved incorrectly.")
    st.write("Error details:")
    st.code(str(error))

    st.write("Fix it using these commands:")
    st.code(
        """
Remove-Item .\\models\\diabetes_model.pkl -Force
python trainer_model.py
python -m streamlit run app.py
        """
    )
    st.stop()


st.success("Model loaded successfully!")


# =====================================================
# 4. Sidebar input
# =====================================================

st.sidebar.header("Enter Patient Information")

pregnancies = st.sidebar.number_input(
    "Pregnancies",
    min_value=0,
    max_value=20,
    value=1,
    step=1,
)

glucose = st.sidebar.number_input(
    "Glucose",
    min_value=0.0,
    max_value=300.0,
    value=120.0,
    step=1.0,
)

blood_pressure = st.sidebar.number_input(
    "Blood Pressure",
    min_value=0.0,
    max_value=200.0,
    value=70.0,
    step=1.0,
)

skin_thickness = st.sidebar.number_input(
    "Skin Thickness",
    min_value=0.0,
    max_value=100.0,
    value=20.0,
    step=1.0,
)

insulin = st.sidebar.number_input(
    "Insulin",
    min_value=0.0,
    max_value=900.0,
    value=80.0,
    step=1.0,
)

bmi = st.sidebar.number_input(
    "BMI",
    min_value=0.0,
    max_value=80.0,
    value=25.0,
    step=0.1,
)

diabetes_pedigree = st.sidebar.number_input(
    "Diabetes Pedigree Function",
    min_value=0.0,
    max_value=3.0,
    value=0.5,
    step=0.01,
)

age = st.sidebar.number_input(
    "Age",
    min_value=1,
    max_value=120,
    value=30,
    step=1,
)


# =====================================================
# 5. Create input dataframe
# =====================================================

input_data = pd.DataFrame(
    [
        {
            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": diabetes_pedigree,
            "Age": age,
        }
    ]
)

input_data = input_data[feature_columns]


# =====================================================
# 6. Show input data
# =====================================================

st.subheader("Input Data")
st.dataframe(input_data, use_container_width=True)


# =====================================================
# 7. Prediction
# =====================================================

if st.button("Predict Diabetes Risk"):
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Result: Diabetes Risk")
        else:
            st.success("Result: No Diabetes Risk")

        st.metric(
            label="Diabetes Risk Probability",
            value=f"{probability * 100:.2f}%",
        )

        st.write("Prediction class:", int(prediction))

    except Exception as error:
        st.error("Prediction failed!")
        st.write("Error details:")
        st.code(str(error))


# =====================================================
# 8. Model performance
# =====================================================

st.divider()
st.subheader("Model Performance")

if METRICS_PATH.exists():
    metrics_df = pd.read_csv(METRICS_PATH)
    st.dataframe(metrics_df, use_container_width=True)
else:
    st.info("Model metrics file not found. Please run: python trainer_model.py")


# =====================================================
# 9. Classification report
# =====================================================

st.subheader("Classification Report")

if REPORT_PATH.exists():
    report_text = REPORT_PATH.read_text(encoding="utf-8")
    st.text(report_text)
else:
    st.info("Classification report not found. Please run: python trainer_model.py")


# =====================================================
# 10. Footer
# =====================================================

st.divider()
st.caption("Built with Python, Scikit-learn and Streamlit")