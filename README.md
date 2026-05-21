# Diabetes Prediction App

A beginner-friendly Machine Learning project that predicts diabetes risk based on patient health measurements.  
This project uses Python, Scikit-learn, Pandas, Joblib, and Streamlit.

## Project Overview

The goal of this project is to build a simple diabetes prediction system using a machine learning model.  
The model is trained using health-related input features such as glucose level, blood pressure, BMI, insulin level, age, and other medical measurements.

After training the model, a Streamlit web app is used to take user input and show the prediction result.

> Note: This project is for educational purposes only. It is not a medical diagnosis tool.

---

## Project Structure

```text
diabetes-prediction-project/
│
├── app.py                  # Streamlit web application
├── trainer_model.py         # Model training script
├── README.md                # Project documentation
├── requirements.txt         # Required Python packages
│
├── data/
│   └── raw/
│       └── diabetes.csv     # Dataset file
│
├── models/
│   └── diabetes_model.pkl   # Saved trained model
│
└── outputs/
    ├── model_metrics.csv
    └── classification_report.txt


Put diabetes.csv inside data/raw/
Then run python trainer_model.py