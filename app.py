
import streamlit as st
import pandas as pd
import pickle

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
with open("urban_traffic_model.pkl", "rb") as file:
    model = pickle.load(file)

# Load feature columns
with open("feature_columns.pkl", "rb") as file:
    feature_columns = pickle.load(file)

st.success("Dataset and ML model loaded successfully!")

st.write("Dataset Preview")
st.dataframe(df.head())

st.write("Dataset Shape:", df.shape)
