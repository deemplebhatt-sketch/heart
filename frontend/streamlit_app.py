import streamlit as st
import requests

st.title("Loan Approval Prediction System")


# User Inputs
age = st.number_input("age", min_value=0)

sex = st.number_input("sex")

cp = st.number_input("cp")

trestbps= st.number_input("trestbps")

chol= st.number_input("chol")

fbs = st.number_input("fbs")

restecg = st.number_input("restecg")

thalach = st.number_input("thalach")

exang = st.number_input("exang")

oldpeak = st.number_input("oldpeak")

slope = st.number_input("slope")

ca = st.number_input("ca")

thal = st.number_input("thal")



# Predict Button
if st.button("Predict Loan Status"):

    payload = {
        "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": trestbps,
                 "chol":chol,
                 "fbs":fbs, 
                 "restecg":restecg, 
                 "thalach":thalach,
                 "exang" :exang,
                 "oldpeak":oldpeak,
                 "slope":slope,
                 "ca":ca,
                 "thal":thal
    }

    # API Call
    response = requests.post("http://127.0.0.1:8000/predict", json=payload)

    result = response.json()

    st.subheader(f"Prediction: {result['prediction']}")

    st.write(f"Approval Probability: {result['approval_probability']}")
