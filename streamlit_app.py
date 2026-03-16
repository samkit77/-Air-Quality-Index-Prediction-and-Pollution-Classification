import streamlit as st
import pandas as pd
import pickle

with open("RF_classifier.pkl","rb") as f1:
    clf_model = pickle.load(f1)
with open("RF_regressor.pkl","rb") as f2:
    reg_model = pickle.load(f2)

st.title("Air quality checker")
mode = st.radio("Choose:", ["Regression", "Classification"])
SOi  = st.number_input("SOi", value=10.0)
Noi  = st.number_input("Noi", value=20.0)
SPMi = st.number_input("SPMi", value=30.0)

X_input = pd.DataFrame([[SOi, Noi, SPMi]], columns=['SOi', 'Noi', 'SPMi'])
if st.button("Predict"):
    if mode == "Regression":
        out = reg_model.predict(X_input)[0]
        st.success(f"Regression prediction: {out}")
    else:
        out = clf_model.predict(X_input)[0]
        st.success(f"Classification prediction: {out}")
