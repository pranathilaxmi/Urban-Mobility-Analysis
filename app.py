
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Urban Mobility Analysis",
    page_icon="🚦",
    layout="wide"
)

# =====================================
# LOAD DATA AND MODEL
# =====================================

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

# =====================================
# SIDEBAR NAVIGATION
# =====================================

st.sidebar.title("🚦 Urban Mobility")
st.sidebar.caption("Smart Traffic Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Traffic Analysis",
        "AI Prediction",
        "Explore Data",
        "Model Explainability",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.success("Dataset and Model Loaded")

# =====================================
# DASHBOARD
# =====================================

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

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    if "Vehicles" in df.columns:

        st.header("📈 Vehicle Distribution")

        fig = px.histogram(
            df,
            x="Vehicles",
            title="Vehicle Count Distribution",
            color_discrete_sequence=["#3498DB"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="dashboard_distribution"
        )

# =====================================
# TRAFFIC ANALYSIS
# =====================================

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

    if "Hour" in df.columns and "Vehicles" in df.columns:

        st.subheader("🚗 Average Traffic by Hour")

        hourly = (
            df.groupby("Hour")["Vehicles"]
            .mean()
            .reset_index()
        )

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

        junction = (
            df.groupby("Junction")["Vehicles"]
            .mean()
            .reset_index()
        )

        fig4 = px.bar(
            junction,
            x="Junction",
            y="Vehicles",
            title="Average Traffic by Junction"
        )

        st.plotly_chart(
            fig4,
            use_container_width=True,
            key="junction_traffic"
        )

    if "Weekday" in df.columns and "Vehicles" in df.columns:

        st.subheader("📅 Weekday Traffic")

        weekday = (
            df.groupby("Weekday")["Vehicles"]
            .mean()
            .reset_index()
        )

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

# =====================================
# AI TRAFFIC PREDICTION
# =====================================

elif page == "AI Prediction":

    st.title("🤖 AI Traffic Prediction")

    st.write(
        "Enter traffic conditions to estimate vehicle count."
    )

    missing_features = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_features:

        st.error(f"Missing features: {missing_features}")

    else:

        input_data = {}

        for col in feature_columns:

            if pd.api.types.is_numeric_dtype(df[col]):

                input_data[col] = st.number_input(
                    f"Enter {col}",
                    value=float(df[col].median()),
                    key=f"prediction_{col}"
                )

            else:

                options = df[col].dropna().unique().tolist()

                input_data[col] = st.selectbox(
                    f"Select {col}",
                    options,
                    key=f"prediction_{col}"
                )

        if st.button("🚀 Predict Traffic", use_container_width=True):

            try:

                input_df = pd.DataFrame(
                    [input_data],
                    columns=feature_columns
                )

                prediction = model.predict(input_df)

                st.success("Prediction Completed!")

                st.metric(
                    "Predicted Vehicle Count",
                    f"{prediction[0]:.2f}"
                )

            except Exception as e:

                st.error(f"Prediction Error: {e}")

# =====================================
# EXPLORE DATA
# =====================================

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

# =====================================
# MODEL EXPLAINABILITY - SHAP
# =====================================

elif page == "Model Explainability":

    st.title("🧠 Explainable Artificial Intelligence")

    st.subheader("Understanding Model Predictions")

    st.write("""
    SHAP (SHapley Additive exPlanations) helps explain
    how different input features influence the predictions
    made by our machine learning model.
    """)

    st.info(
        "Feature importance shows which input variables "
        "have the greatest influence on model predictions."
    )

    if st.button("🔍 Generate SHAP Analysis"):

        try:

            with st.spinner("Generating SHAP explanations..."):

                background = df[feature_columns].sample(
                    min(20, len(df)),
                    random_state=42
                )

                sample_data = df[feature_columns].sample(
                    min(20, len(df)),
                    random_state=21
                )

                explainer = shap.Explainer(
                    model.predict,
                    background,
                    algorithm="permutation"
                )

                shap_values = explainer(
                    sample_data,
                    max_evals=2 * len(feature_columns) + 1
                )

            st.success("SHAP Analysis Completed!")

            # Feature Importance
            st.subheader("📊 Feature Importance")

            importance = pd.DataFrame({
                "Feature": feature_columns,
                "Importance": abs(
                    shap_values.values
                ).mean(axis=0)
            })

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            fig1 = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance using SHAP"
            )

            fig1.update_layout(
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig1,
                use_container_width=True,
                key="shap_importance"
            )

            # SHAP Summary
            st.subheader("📈 SHAP Summary Plot")

            shap.plots.beeswarm(
                shap_values,
                show=False,
                max_display=12
            )

            fig2 = plt.gcf()

            st.pyplot(
                fig2,
                use_container_width=True
            )

            plt.close(fig2)

            st.write(
                "Larger absolute SHAP values indicate "
                "a greater contribution to the prediction."
            )

        except Exception as e:

            st.error(f"SHAP Analysis Error: {e}")

# =====================================
# ABOUT PROJECT
# =====================================

elif page == "About Project":

    st.title("📚 About Urban Mobility Analysis")

    st.write("""
    Urban Mobility Analysis is a machine learning-based
    traffic analysis and prediction dashboard.

    It analyzes urban traffic patterns and estimates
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
    - SHAP
    - Matplotlib
    - Machine Learning
    """)

    st.subheader("🎯 Project Objectives")

    st.write("""
    1. Analyze urban traffic patterns.
    2. Identify peak traffic hours.
    3. Compare traffic across junctions.
    4. Predict vehicle counts using Machine Learning.
    5. Explain model predictions using SHAP.
    6. Provide interactive visualizations.
    """)

    st.subheader("📊 Dataset Information")

    st.write("Total Records:", len(df))
    st.write("Total Features:", len(df.columns))

    st.caption(
        "Urban Mobility Analysis | AI-Based Traffic Intelligence"
    )
