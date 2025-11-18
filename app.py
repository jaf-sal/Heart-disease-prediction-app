import streamlit as st   
import numpy as np 
import tensorflow as tf 
import joblib 
from tensorflow.keras.models import load_model


rnn_model=load_model("models/rnn_model.h5")
sk_model=joblib.load("models/sklearn_model.pkl")

st.title("Heart Disease Prediction App")
st.write("predict heart disease using both RNN and Logistic regression ")

#input 
st.header("enter patient Details")

age = st.number_input("Age", 1, 120, 50)
sex = st.selectbox("Sex (1 = Male, 0 = Female)", [1, 0])
cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 50, 250, 120)
chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)", [1, 0])
restecg = st.selectbox("Resting ECG Results (0–2)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate Achieved", 60, 250, 150)
exang = st.selectbox("Exercise Induced Angina (1 = Yes, 0 = No)", [1, 0])
oldpeak = st.number_input("ST Depression", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope of Peak Exercise ST Segment (0–2)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (0–3)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect)", [1, 2, 3])

if st.button("predict"):
    #convert inputs to numpy array
    features=np.array([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]])
    #RNN expects 3D
    features_rnn=features.reshape((features.shape[0],1,features.shape[1]))
    
    #prediction
    rnn_pred=(rnn_model.predict(features_rnn)>0.5).astype(int)[0][0]
    sk_pred=sk_model.predict(features)[0]
    
    st.subheader("RNN model prediction:")
    st.write("Heart Disease Detected" if rnn_pred == 1 else"No Heart Disease")
    
    st.subheader("Logistic Regression Prediction:")
    st.write("Heart Disease Detected" if sk_pred == 1 else"No Heart Disease")