
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best_churn_model.pkl"
OPTIMIZED_MODEL_PATH = PROJECT_DIR / "models" / "optimized_churn_model.pkl"
COMPARISON_PATH = PROJECT_DIR / "models" / "model_comparison.csv"


@st.cache_resource
def load_model():
    model_path = MODEL_PATH if MODEL_PATH.stat().st_size > 1024 else OPTIMIZED_MODEL_PATH
    return joblib.load(model_path)


def tenure_group(tenure):
    if tenure <= 12:
        return "New"
    if tenure <= 24:
        return "Regular"
    if tenure <= 48:
        return "Established"
    return "Loyal"


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

st.title("Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the company.")

model = load_model()

st.sidebar.header("Customer Information")

gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1])
partner = st.sidebar.selectbox("Partner", ["Yes", "No"])
dependents = st.sidebar.selectbox("Dependents", ["Yes", "No"])

tenure = st.sidebar.slider("Tenure (Months)", 0, 72, 12)
phone_service = st.sidebar.selectbox("Phone Service", ["Yes", "No"])
multiple_lines = st.sidebar.selectbox(
    "Multiple Lines", ["No", "Yes", "No phone service"]
)
internet_service = st.sidebar.selectbox(
    "Internet Service", ["DSL", "Fiber optic", "No"]
)
online_security = st.sidebar.selectbox(
    "Online Security", ["No", "Yes", "No internet service"]
)
online_backup = st.sidebar.selectbox(
    "Online Backup", ["No", "Yes", "No internet service"]
)
device_protection = st.sidebar.selectbox(
    "Device Protection", ["No", "Yes", "No internet service"]
)
tech_support = st.sidebar.selectbox(
    "Tech Support", ["No", "Yes", "No internet service"]
)
streaming_tv = st.sidebar.selectbox(
    "Streaming TV", ["No", "Yes", "No internet service"]
)
streaming_movies = st.sidebar.selectbox(
    "Streaming Movies", ["No", "Yes", "No internet service"]
)

contract = st.sidebar.selectbox(
    "Contract", ["Month-to-month", "One year", "Two year"]
)
paperless_billing = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
)
monthly_charges = st.sidebar.number_input(
    "Monthly Charges", min_value=0.0, max_value=500.0, value=70.0
)
total_charges = st.sidebar.number_input(
    "Total Charges", min_value=0.0, max_value=100000.0, value=840.0
)

if st.sidebar.button("Predict Customer Churn", type="primary"):
    input_data = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "TenureGroup": tenure_group(tenure),
            }
        ]
    )

    prediction = model.predict(input_data)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0][1]
    else:
        probability = None

    if prediction == 1:
        st.error("Customer is likely to churn.")
    else:
        st.success("Customer is likely to stay.")

    if probability is not None:
        st.metric("Churn Probability", f"{probability:.1%}")

if COMPARISON_PATH.exists():
    with st.expander("Model comparison"):
        st.dataframe(pd.read_csv(COMPARISON_PATH), use_container_width=True)
