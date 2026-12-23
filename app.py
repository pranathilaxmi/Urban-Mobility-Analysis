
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

# Traffic Analysis
st.header("🚦 Traffic Analysis")

st.subheader("Dataset Overview")

numeric_columns = df.select_dtypes(include="number").columns.tolist()

selected_column = st.selectbox(
    "Select a feature to analyze",
    numeric_columns
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribution")
    st.bar_chart(df[selected_column].value_counts().head(15))

with col2:
    st.subheader("Trend")
    st.line_chart(df[selected_column].head(100))

# Traffic Pattern Analysis
st.header("📈 Traffic Pattern Insights")

# Average traffic by hour
st.subheader("1. Average Traffic by Hour")

hourly_traffic = df.groupby("Hour")["Vehicles"].mean()

st.bar_chart(hourly_traffic)

# Traffic by junction
st.subheader("2. Average Traffic by Junction")

junction_traffic = df.groupby("Junction")["Vehicles"].mean()

st.bar_chart(junction_traffic)

# Traffic by weekday
st.subheader("3. Traffic by Weekday")

weekday_traffic = df.groupby("Weekday")["Vehicles"].mean()

st.line_chart(weekday_traffic)
