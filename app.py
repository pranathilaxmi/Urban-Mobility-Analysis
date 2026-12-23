
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(
    page_title="Urban Mobility Analysis",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Urban Mobility Analysis")
st.subheader("Traffic Analysis and Prediction Dashboard")

# Load dataset and model
df = pd.read_csv("cleaned_urban_mobility.csv")
model = joblib.load("urban_traffic_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.success("Dataset and ML model loaded successfully!")

# Dataset Preview
st.header("📁 Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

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

# Traffic Analysis
st.header("🚦 Traffic Analysis")

numeric_columns = df.select_dtypes(include="number").columns.tolist()

selected_column = st.selectbox(
    "Select a feature to analyze",
    numeric_columns
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Distribution")

    fig1 = px.histogram(
        df,
        x=selected_column,
        title=f"Distribution of {selected_column}"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True,
        key="traffic_distribution"
    )

with col2:
    st.subheader("Trend")

    fig2 = px.line(
        df.head(100),
        y=selected_column,
        title=f"Trend of {selected_column}"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True,
        key="traffic_trend"
    )

# Traffic Pattern Analysis
st.header("📈 Traffic Pattern Insights")

st.subheader("1. Average Traffic by Hour")

hourly_traffic = df.groupby("Hour")["Vehicles"].mean()
st.bar_chart(hourly_traffic)

st.subheader("2. Average Traffic by Junction")

junction_traffic = df.groupby("Junction")["Vehicles"].mean()
st.bar_chart(junction_traffic)

st.subheader("3. Traffic by Weekday")

weekday_traffic = df.groupby("Weekday")["Vehicles"].mean()
st.line_chart(weekday_traffic)

# AI Traffic Prediction
st.header("🤖 AI Traffic Prediction")

st.write("Enter traffic details to predict vehicle count.")

input_data = {}

missing_features = [
    col for col in feature_columns if col not in df.columns
]

if missing_features:
    st.error(f"Missing model features: {missing_features}")
else:
    for col in feature_columns:
        if df[col].dtype == "object":
            options = df[col].dropna().unique().tolist()

            input_data[col] = st.selectbox(
                f"Select {col}",
                options,
                key=f"prediction_{col}"
            )
        else:
            input_data[col] = st.number_input(
                f"Enter {col}",
                value=float(df[col].median()),
                key=f"prediction_{col}"
            )

    if st.button("Predict Traffic"):
        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        prediction = model.predict(input_df)

        st.success(
            f"Predicted Traffic: {prediction[0]:.2f} vehicles"
        )

# Traffic Level Classification
st.header("🚦 Traffic Level Classification")

traffic_column = "Vehicles"

if traffic_column in df.columns:
    q33 = df[traffic_column].quantile(0.33)
    q66 = df[traffic_column].quantile(0.66)

    low = (df[traffic_column] < q33).sum()

    medium = (
        (df[traffic_column] >= q33) &
        (df[traffic_column] < q66)
    ).sum()

    high = (df[traffic_column] >= q66).sum()

    traffic_levels = pd.DataFrame({
        "Traffic Level": ["Low", "Medium", "High"],
        "Records": [low, medium, high]
    })

    st.bar_chart(
        traffic_levels.set_index("Traffic Level")
    )

    st.dataframe(
        traffic_levels,
        use_container_width=True
    )

# Interactive Traffic Filters
st.header("🔎 Explore Traffic Data")

col1, col2 = st.columns(2)

with col1:
    junctions = sorted(df["Junction"].dropna().unique())

    selected_junction = st.selectbox(
        "Select Junction",
        junctions
    )

with col2:
    hours = sorted(df["Hour"].dropna().unique())

    selected_hour = st.selectbox(
        "Select Hour",
        hours
    )

filtered_df = df[
    (df["Junction"] == selected_junction) &
    (df["Hour"] == selected_hour)
]

st.subheader("Filtered Traffic Records")
st.write("Records found:", len(filtered_df))

st.dataframe(
    filtered_df,
    use_container_width=True
)

st.download_button(
    "📥 Download Filtered Data",
    filtered_df.to_csv(index=False),
    "filtered_traffic_data.csv",
    "text/csv"
)

st.divider()
st.caption("Urban Mobility Analysis | AI-Based Traffic Analysis and Prediction")
