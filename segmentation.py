import streamlit as st
import pandas as pd
import joblib
import numpy as np

kmeans = joblib.load("customer_segmentation_kmeans.pkl")
scaler = joblib.load("scaler.pkl")
st.title("Customer Segmentation Clustering")
st.write("Enter customer details to predict their segment:")

age = st.number_input("Age", min_value=0, max_value=100, value=35)
income = st.number_input("Income", min_value=0, max_value=200000, value=50000)
total_spendings = st.number_input("Total Spendings (Sum of purchases)", min_value=0, max_value=5000, value=1000)
num_web_purchases = st.number_input("Number of Web Purchases", min_value=0, max_value=100, value=10)
num_store_purchases = st.number_input("Number of Store Purchases", min_value=0, max_value=100, value=10)
num_web_visits = st.number_input("Number of Web Visits", min_value=0, max_value=50, value=3)
recency = st.number_input("Recency (Days since last purchase)", min_value=0, max_value=365, value=30)

input_data = pd.DataFrame({
    "Income": [income],
    "Age": [age],
    "Recency": [recency],
    "Total_Spending": [total_spendings],
    "NumWebPurchases": [num_web_purchases],
    "NumStorePurchases": [num_store_purchases],
    "NumWebVisitsMonth": [num_web_visits],
   
})

scaled_input = scaler.transform(input_data)

if st.button("Predict Segment"):
    cluster = kmeans.predict(scaled_input)[0]
    st.success(f"Predicted Segment {cluster}.")
    st.write(f"The customer belongs to Segment {cluster}.")

