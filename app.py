import streamlit as st
import joblib
import numpy as np

model = joblib.load('model.joblib')
scaler = joblib.load('scaler.joblib')

st.title("🌸 Iris Flower Prediction")
st.write("Sliders move chey, flower ye type o chupisthundi")

sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width", 0.1, 2.5, 0.2)

if st.button("Predict"):
    data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    species = ["Setosa", "Versicolor", "Virginica"]
    st.success(f"Idhi : {species[prediction[0]]} 🌸")