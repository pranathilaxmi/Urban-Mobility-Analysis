
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Urban Mobility Analysis",
    page_icon="🚦",
    layout="wide"
)

# ---------------------------------
# LOAD DATA AND MODEL
# ---------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_urban_mobility.csv")

@st.cache_resource
def load_model():
    model = joblib.load("urban_traffic_model.pkl")
    features = joblib.load("feature_columns.pkl")
    return model, features

df = load_data()
model, feature_columns = load_model()

# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("🚦 Urban Mobility")
st.sidebar.caption("Traffic Intelligence Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Traffic Analysis",
        "AI Prediction",
        "Explore Data",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("Dataset and Model Loaded")

# ---------------------------------
# DASHBOARD PAGE
# ---------------------------------

if page == "Dashboard":

    st.title("🚦 Urban Mobility Analysis")
    st.subheader("Smart Traffic Analysis and Prediction")

    st.success("AI Model and Dataset Loaded Successfully!")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Total Features", len(df.columns))

    with col3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    st.divider()

    st.header("📊 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.header("📈 Traffic Overview")

    if "Vehicles" in df.columns:
        fig = px.histogram(
            df,
            x="Vehicles",
            title="Vehicle Count Distribution",
            color_discrete_sequence=["#3498DB"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="dashboard_vehicle_distribution"
        )

# ---------------------------------
# TRAFFIC ANALYSIS PAGE
# ---------------------------------

elif page == "Traffic Analysis":

    st.title("📈 Traffic Analysis")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    selected_column = st.selectbox(
        "Choose Feature",
        numeric_columns
    )

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.histogram(
            df,
            x=selected_column,
            title=f"{selected_column} Distribution"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True,
            key="analysis_distribution"
        )

    with col2:
        fig2 = px.line(
            df.head(100),
            y=selected_column,
            title=f"{selected_column} Trend"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True,
            key="analysis_trend"
        )

    st.divider()

    if "Hour" in df.columns and "Vehicles" in df.columns:

        st.subheader("🚗 Average Traffic by Hour")

        hourly = df.groupby("Hour")["Vehicles"].mean().reset_index()

        fig3 = px.line(
            hourly,
            x="Hour",
            y="Vehicles",
            markers=True,
            title="Hourly Traffic Pattern"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True,
            key="hourly_traffic"
        )

    if "Junction" in df.columns and "Vehicles" in df.columns:

        st.subheader("🚦 Junction Traffic Comparison")

        junction = df.groupby("Junction")["Vehicles"].mean().reset_index()

        fig4 = px.bar(
            junction,
            x="Junction",
            y="Vehicles",
            title="Average Traffic by Junction",
            color="Vehicles"
        )

        st.plotly_chart(
            fig4,
            use_container_width=True,
            key="junction_traffic"
        )

    if "Weekday" in df.columns and "Vehicles" in df.columns:

        st.subheader("📅 Weekday Traffic")

        weekday = df.groupby("Weekday")["Vehicles"].mean().reset_index()

        fig5 = px.line(
            weekday,
            x="Weekday",
            y="Vehicles",
            markers=True,
            title="Average Traffic by Weekday"
        )

        st.plotly_chart(
            fig5,
            use_container_width=True,
            key="weekday_traffic"
        )

# ---------------------------------
# AI PREDICTION PAGE
# ---------------------------------

elif page == "AI Prediction":

    st.title("🤖 AI Traffic Prediction")

    st.write(
        "Enter traffic conditions to estimate the vehicle count."
    )

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:

        st.error(
            f"Missing model features: {missing_features}"
        )

    else:

        input_data = {}

        for col in feature_columns:

            if pd.api.types.is_numeric_dtype(df[col]):

                input_data[col] = st.number_input(
                    f"Enter {col}",
                    value=float(df[col].median()),
                    key=f"ai_{col}"
                )

            else:

                options = df[col].dropna().unique().tolist()

                input_data[col] = st.selectbox(
                    f"Select {col}",
                    options,
                    key=f"ai_{col}"
                )

        if st.button("🚀 Predict Traffic", use_container_width=True):

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            try:
                prediction = model.predict(input_df)

                st.success("Prediction Completed!")

                st.metric(
                    "Predicted Vehicle Count",
                    f"{prediction[0]:.2f}"
                )

            except Exception as e:
                st.error(f"Prediction Error: {e}")

# ---------------------------------
# EXPLORE DATA PAGE
# ---------------------------------

elif page == "Explore Data":

    st.title("🔎 Explore Traffic Data")

    col1, col2 = st.columns(2)

    with col1:

        if "Junction" in df.columns:

            junctions = sorted(
                df["Junction"].dropna().unique().tolist()
            )

            selected_junction = st.selectbox(
                "Select Junction",
                junctions
            )

        else:
            selected_junction = None

    with col2:

        if "Hour" in df.columns:

            hours = sorted(
                df["Hour"].dropna().unique().tolist()
            )

            selected_hour = st.selectbox(
                "Select Hour",
                hours
            )

        else:
            selected_hour = None

    filtered_df = df.copy()

    if selected_junction is not None:
        filtered_df = filtered_df[
            filtered_df["Junction"] == selected_junction
        ]

    if selected_hour is not None:
        filtered_df = filtered_df[
            filtered_df["Hour"] == selected_hour
        ]

    st.metric("Filtered Records", len(filtered_df))

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.download_button(
        "📥 Download Filtered CSV",
        filtered_df.to_csv(index=False),
        "urban_mobility_filtered.csv",
        "text/csv"
    )

# ---------------------------------
# ABOUT PROJECT PAGE
# ---------------------------------

elif page == "About Project":

    st.title("📚 About Urban Mobility Analysis")

    st.write("""
    Urban Mobility Analysis is a machine learning-based
    traffic analysis and prediction dashboard.

    The project analyzes urban traffic patterns and estimates
    vehicle counts using a trained machine learning model.
    """)

    st.subheader("🛠 Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost
    - Streamlit
    - Plotly
    - Machine Learning
    """)

    st.subheader("🎯 Project Objectives")

    st.write("""
    1. Analyze urban traffic patterns.
    2. Identify busy traffic hours.
    3. Compare traffic across junctions.
    4. Predict vehicle counts using Machine Learning.
    5. Provide interactive traffic visualizations.
    """)

    st.subheader("📊 Dataset Information")

    st.write("Total Records:", len(df))
    st.write("Total Features:", len(df.columns))

    st.caption(
        "Urban Mobility Analysis | AI-Based Traffic Intelligence"
    )
