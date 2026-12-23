
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Urban Mobility Analysis",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Urban Mobility Analysis")
st.subheader("Traffic Analysis and Prediction Dashboard")

# Load dataset
df = pd.read_csv("cleaned_urban_mobility.csv")

# Load trained model
model = joblib.load("urban_traffic_model.pkl")

feature_columns = joblib.load("feature_columns.pkl")

st.success("Dataset and ML model loaded successfully!")

st.write("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)
