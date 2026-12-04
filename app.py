
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "cancer_model.pkl"

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🎗️",
    layout="wide"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# Application heading
st.title("🎗️ Breast Cancer Prediction System")

st.write(
    "An educational machine learning application "
    "using Logistic Regression to classify breast tumour measurements."
)

st.info(
    "Enter the 30 measurements below to generate a model prediction."
)

# Feature names
feature_names = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave points_worst", "symmetry_worst",
    "fractal_dimension_worst"
]

st.subheader("Enter Tumour Measurements")

# Input form
with st.form("prediction_form"):

    input_values = {}

    # Display inputs in three columns
    columns = st.columns(3)

    for index, feature in enumerate(feature_names):
        with columns[index % 3]:
            input_values[feature] = st.number_input(
                feature.replace("_", " ").title(),
                min_value=0.0,
                value=0.0,
                format="%.6f"
            )

    submit = st.form_submit_button(
        "Predict Diagnosis",
        use_container_width=True
    )

# Prediction
if submit:

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]

    malignant_index = list(model.classes_).index("M")
    benign_index = list(model.classes_).index("B")

    st.subheader("Prediction Result")

    if prediction == "M":
        st.error("Model Prediction: Malignant")
    else:
        st.success("Model Prediction: Benign")

    st.write(
        f"Predicted class probability — Benign: "
        f"{probabilities[benign_index] * 100:.2f}%"
    )

    st.write(
        f"Predicted class probability — Malignant: "
        f"{probabilities[malignant_index] * 100:.2f}%"
    )

    st.caption(
        "These probabilities are model outputs, not clinical "
        "diagnostic certainty."
    )



# CSV Batch Prediction
st.divider()

st.header("📂 Batch Prediction Using CSV")

st.write(
    "Upload a CSV file containing tumour measurements "
    "to predict multiple records at once."
)

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"],
    key="batch_csv"
)

if uploaded_file is not None:

    try:
        batch_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")
        st.dataframe(batch_df.head())

        # Check required columns
        missing_columns = [
            col for col in feature_names
            if col not in batch_df.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        else:
            # Select the 30 model features
            batch_X = batch_df[feature_names].copy()

            # Convert columns to numeric
            for col in feature_names:
                batch_X[col] = pd.to_numeric(
                    batch_X[col],
                    errors="coerce"
                )

            # Check missing or invalid values
            if batch_X.isnull().any().any():
                st.error(
                    "The uploaded CSV contains missing or "
                    "non-numeric values in the required features. "
                    "Please clean the file and upload it again."
                )

            else:
                if st.button("Predict All Records"):

                    # Generate predictions
                    predictions = model.predict(batch_X)
                    probabilities = model.predict_proba(batch_X)

                    benign_index = list(model.classes_).index("B")
                    malignant_index = list(model.classes_).index("M")

                    # Create results dataframe
                    results_df = batch_df.copy()

                    results_df["Predicted_Diagnosis"] = predictions

                    results_df["Benign_Probability"] = (
                        probabilities[:, benign_index] * 100
                    ).round(2)

                    results_df["Malignant_Probability"] = (
                        probabilities[:, malignant_index] * 100
                    ).round(2)

                    # Display results
                    st.subheader("Prediction Results")
                    st.dataframe(results_df)

                    # Prediction summary
                    total = len(results_df)
                    benign_count = (predictions == "B").sum()
                    malignant_count = (predictions == "M").sum()

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Records", total)
                    col2.metric("Benign Predictions", int(benign_count))
                    col3.metric("Malignant Predictions", int(malignant_count))

                    # Download results
                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇️ Download Prediction Results",
                        data=csv_data,
                        file_name="breast_cancer_predictions.csv",
                        mime="text/csv"
                    )

    except Exception as e:
        st.error(f"Unable to process CSV file: {e}")


st.warning(
    "Medical disclaimer: This application is for educational and "
    "academic demonstration only. It is not clinically validated "
    "and must not be used to diagnose cancer or guide medical decisions. "
    "Consult a qualified healthcare professional for medical evaluation."
)

st.caption("Developed using Python, Pandas, Scikit-learn and Streamlit.")
