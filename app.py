import streamlit as st
import numpy as np
import joblib

model = joblib.load("models/logistic_model.pkl")
scaler = joblib.load("models/scaler.pkl")

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="centered"
)

st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }

    h1 {
        text-align: center;
        color: white;
    }

    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        border-radius: 10px;
        height: 3em;
        font-size: 18px;
    }

    .result {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 22px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

st.title("🩺 Diabetes Prediction System")

st.write("Enter patient details below")

pregnancies = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose Level", 0, 300)
bp = st.number_input("Blood Pressure", 0, 200)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 70.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 120)

if st.button("Predict"):

    data = np.array([[
        pregnancies,
        glucose,
        bp,
        skin,
        insulin,
        bmi,
        dpf,
        age
    ]])

    data = scaler.transform(data)

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.markdown(
            f"""
            <div class='result' style='background-color:#ff4b4b;color:white;'>
                High Chances of Diabetes<br>
                Probability: {probability:.2f}
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f"""
            <div class='result' style='background-color:#00c853;color:white;'>
                Low Chances of Diabetes<br>
                Probability: {probability:.2f}
            </div>
            """,
            unsafe_allow_html=True
        )