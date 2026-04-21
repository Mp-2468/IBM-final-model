"""
Customer Churn Prediction — Streamlit Web Application
Course  : B.Tech – Gen AI (2nd Semester)
Dataset : Customertravel.csv
Model   : Random Forest Classifier
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a73e8;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .churn-box {
        background: #fdecea;
        border-left: 6px solid #e53935;
        padding: 1rem 1.5rem;
        border-radius: 6px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #c62828;
    }
    .safe-box {
        background: #e8f5e9;
        border-left: 6px solid #43a047;
        padding: 1rem 1.5rem;
        border-radius: 6px;
        font-size: 1.2rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        border: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["encoders"], bundle["feature_names"]

try:
    model, encoders, feature_names = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">✈️ Customer Churn Prediction</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">End-to-End ML Solution | Random Forest Classifier | '
    'B.Tech Gen AI – 2nd Semester</div>',
    unsafe_allow_html=True
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar – Model Info
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Information")
    st.markdown("**Algorithm:** Random Forest")
    st.markdown("**Dataset:** Customertravel.csv")
    st.markdown("**Samples:** 954")
    st.markdown("**Features:** 6")
    st.markdown("**Accuracy:** ~87.4%")
    st.markdown("**ROC-AUC:** ~94.7%")
    st.markdown("---")
    st.markdown("**Feature Importance**")
    features_imp = {
        "Age": 29.9,
        "ServicesOpted": 23.5,
        "FrequentFlyer": 18.1,
        "AnnualIncomeClass": 13.7,
        "AccountSynced": 9.9,
        "BookedHotel": 4.9,
    }
    for feat, imp in features_imp.items():
        st.markdown(f"• `{feat}` — **{imp}%**")

    st.markdown("---")
    st.info("Fill in customer details on the right and click **Predict** to get the churn probability.")

# ─────────────────────────────────────────────────────────────────────────────
# Main Layout – Two columns
# ─────────────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("🧾 Enter Customer Details")

    age = st.slider("Customer Age", min_value=18, max_value=80, value=35, step=1)

    frequent_flyer = st.selectbox(
        "Frequent Flyer",
        options=["No", "Yes", "No Record"],
        help="Is the customer a frequent flyer?"
    )

    annual_income = st.selectbox(
        "Annual Income Class",
        options=["Low Income", "Middle Income", "High Income"],
        help="Customer's annual income bracket"
    )

    services_opted = st.slider(
        "Number of Services Opted",
        min_value=1, max_value=9, value=4,
        help="Total number of travel services used by the customer"
    )

    account_synced = st.selectbox(
        "Account Synced to Social Media",
        options=["No", "Yes"],
        help="Is the customer's account linked to social media?"
    )

    booked_hotel = st.selectbox(
        "Booked Hotel or Not",
        options=["No", "Yes"],
        help="Has the customer booked a hotel through the platform?"
    )

    predict_btn = st.button("🔍 Predict Churn", use_container_width=True, type="primary")

# ─────────────────────────────────────────────────────────────────────────────
# Prediction Logic
# ─────────────────────────────────────────────────────────────────────────────
with col2:
    st.subheader("📈 Prediction Result")

    if not model_loaded:
        st.error("⚠️ model.pkl not found. Please ensure the model file is in the same directory as app.py.")
    elif predict_btn:
        # Build input dataframe
        input_data = pd.DataFrame({
            "Age": [age],
            "FrequentFlyer": [frequent_flyer],
            "AnnualIncomeClass": [annual_income],
            "ServicesOpted": [services_opted],
            "AccountSyncedToSocialMedia": [account_synced],
            "BookedHotelOrNot": [booked_hotel],
        })

        # Encode categorical features
        for col, le in encoders.items():
            if col in input_data.columns:
                # Handle unseen labels gracefully
                val = input_data[col].iloc[0]
                if val in le.classes_:
                    input_data[col] = le.transform([val])
                else:
                    input_data[col] = 0

        # Reorder columns to match training feature order
        input_data = input_data[feature_names]

        # Predict
        prediction  = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        churn_prob  = probability[1] * 100
        safe_prob   = probability[0] * 100

        # Display result
        if prediction == 1:
            st.markdown(
                f'<div class="churn-box">⚠️ HIGH CHURN RISK<br>'
                f'Churn Probability: {churn_prob:.1f}%</div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div class="safe-box">✅ LOW CHURN RISK<br>'
                f'Retention Probability: {safe_prob:.1f}%</div>',
                unsafe_allow_html=True
            )

        st.markdown("#### Probability Breakdown")
        st.progress(int(churn_prob))

        # Gauge-style donut chart
        fig, ax = plt.subplots(figsize=(5, 4))
        sizes   = [churn_prob, safe_prob]
        colors  = ["#e53935", "#43a047"]
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=["Churn", "No Churn"],
            autopct="%1.1f%%",
            colors=colors,
            startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2},
            textprops={"fontsize": 12},
        )
        for at in autotexts:
            at.set_fontweight("bold")
        ax.set_title("Churn vs Retention Probability", fontsize=13, fontweight="bold", pad=10)
        st.pyplot(fig)
        plt.close()

        # Input summary
        st.markdown("#### 📋 Input Summary")
        summary_df = pd.DataFrame({
            "Feature": ["Age", "Frequent Flyer", "Annual Income",
                        "Services Opted", "Social Media Sync", "Hotel Booked"],
            "Value": [age, frequent_flyer, annual_income,
                      services_opted, account_synced, booked_hotel],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    else:
        st.info("👈 Fill in the customer details and click **Predict Churn** to see the result.")

        # Show feature importance chart
        st.markdown("#### 📊 Feature Importance")
        feat_names = ["Age", "ServicesOpted", "FrequentFlyer",
                      "AnnualIncomeClass", "AccountSynced", "BookedHotel"]
        feat_vals  = [0.299, 0.235, 0.181, 0.137, 0.099, 0.049]

        fig, ax = plt.subplots(figsize=(6, 4))
        colors  = ["#1a73e8"] * len(feat_names)
        bars    = ax.barh(feat_names[::-1], feat_vals[::-1], color=colors[::-1], edgecolor="white")
        for bar, val in zip(bars, feat_vals[::-1]):
            ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=9)
        ax.set_xlabel("Importance Score")
        ax.set_title("Feature Importance – Random Forest", fontweight="bold")
        ax.set_xlim(0, 0.37)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# Batch Prediction Section
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📂 Batch Prediction (Upload CSV)")

uploaded_file = st.file_uploader(
    "Upload a CSV file with the same columns as the training dataset (without the Target column).",
    type=["csv"]
)

if uploaded_file and model_loaded:
    batch_df = pd.read_csv(uploaded_file)
    st.write("**Uploaded Data Preview:**")
    st.dataframe(batch_df.head(), use_container_width=True)

    batch_enc = batch_df.copy()
    for col, le in encoders.items():
        if col in batch_enc.columns:
            batch_enc[col] = batch_enc[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

    try:
        preds   = model.predict(batch_enc[feature_names])
        probas  = model.predict_proba(batch_enc[feature_names])[:, 1]
        batch_df["Churn_Prediction"] = preds
        batch_df["Churn_Probability"] = np.round(probas * 100, 2)

        st.success(f"✅ Predictions generated for {len(batch_df)} customers.")
        st.dataframe(batch_df, use_container_width=True)

        csv_out = batch_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Predictions as CSV",
            data=csv_out,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<center><small>Customer Churn Prediction | B.Tech Gen AI | "
    "Random Forest Classifier | Streamlit Deployment</small></center>",
    unsafe_allow_html=True,
)
