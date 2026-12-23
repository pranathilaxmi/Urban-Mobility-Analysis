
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

# Dashboard Overview
st.header("📊 Dashboard Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Records", f"{df.shape[0]:,}")

with col2:
    st.metric("Total Features", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.divider()

st.subheader("Dataset Information")
st.write("Number of Rows:", df.shape[0])
st.write("Number of Columns:", df.shape[1])
