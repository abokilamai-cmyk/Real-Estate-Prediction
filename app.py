import streamlit as st
import pandas as pd
import joblib
model = joblib.load("best_model.joblib")
st.title("Real Estate Price Prediction")
st.write("Predict the price of a house using Machine Learning")
st.header("Enter House Information")

transaction_date = st.number_input("Transaction Date", value=2013.5)
house_age = st.number_input("House Age", value=10.0)
distance_to_mrt = st.number_input("Distance to MRT", value=1000.0)
convenience_stores = st.number_input("Convenience Stores", value=5)
latitude = st.number_input("Latitude", value=24.9)
longitude = st.number_input("Longitude", value=121.5)
if st.button("Predict"):
    input_data = pd.DataFrame([[
        transaction_date,
        house_age,
        distance_to_mrt,
        convenience_stores,
        latitude,
        longitude
    ]], columns=[
        "transaction_date",
        "house_age",
        "distance_to_mrt",
        "convenience_stores",
        "latitude",
        "longitude"
    ])

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: {prediction[0]:.2f}")
