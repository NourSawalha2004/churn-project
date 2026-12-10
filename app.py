"""Churn decision-support app (Nour).

    streamlit run app.py

Loads the final model from models/model.joblib and the decision threshold from
models/threshold.json. Enter one customer's details and get a risk score and a decision.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from config import ALL_FEATURES, MODEL_PATH, THRESHOLD_PATH  # noqa: E402
from preprocessing import load_train  # noqa: E402


# ---------- Load model, threshold and reference scores (cached: runs once) ----------
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    info = json.loads(THRESHOLD_PATH.read_text())
    X_train, _ = load_train()
    train_scores = model.predict_proba(X_train)[:, 1]   # used to rank a new customer
    return model, info, np.sort(train_scores)


model, info, train_scores = load_model()
threshold = float(info["threshold"])

st.set_page_config(page_title="Customer Churn Risk", layout="centered")
st.title("Customer Churn Risk")
st.write(
    "Decision support for the **customer-retention team**: enter a customer's details to see "
    "whether the model recommends contacting them with a retention offer."
)
st.caption(f"Model: {info.get('model', 'unknown')} | Decision threshold: {threshold:.2f} "
           f"| Assumed cost of a missed churner = {info.get('cost_fn', 5)}x the cost of an unneeded offer")

# ---------- Input form ----------
with st.form("customer"):
    st.subheader("Account")
    c1, c2 = st.columns(2)
    tenure = c1.number_input("Tenure (months with the company)", 0, 72, 12)
    contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    monthly = c1.number_input("Monthly charges ($)", 18.0, 120.0, 70.0, step=0.5)
    total = c2.number_input("Total charges so far ($)", 0.0, 9000.0, float(round(12 * 70.0, 2)),
                            help="Usually close to tenure x monthly charges.")
    payment = c1.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
    paperless = c2.selectbox("Paperless billing", ["Yes", "No"])

    st.subheader("Services")
    c1, c2 = st.columns(2)
    phone = c1.selectbox("Phone service", ["Yes", "No"])
    multiple = c2.selectbox("Multiple lines", ["No", "Yes"],
                            help="Ignored if there is no phone service.")
    internet = c1.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    st.caption("The add-ons below are ignored if the customer has no internet service.")
    c1, c2, c3 = st.columns(3)
    security = c1.selectbox("Online security", ["No", "Yes"])
    backup = c2.selectbox("Online backup", ["No", "Yes"])
    protection = c3.selectbox("Device protection", ["No", "Yes"])
    support = c1.selectbox("Tech support", ["No", "Yes"])
    tv = c2.selectbox("Streaming TV", ["No", "Yes"])
    movies = c3.selectbox("Streaming movies", ["No", "Yes"])

    st.subheader("Customer")
    c1, c2, c3, c4 = st.columns(4)
    gender = c1.selectbox("Gender", ["Female", "Male"])
    senior = c2.selectbox("Senior (65+)", ["No", "Yes"])
    partner = c3.selectbox("Partner", ["No", "Yes"])
    dependents = c4.selectbox("Dependents", ["No", "Yes"])

    submitted = st.form_submit_button("Predict", type="primary")

if not submitted:
    st.stop()

# ---------- Build one row with exactly the same columns as the training data ----------
no_net = internet == "No"
addon = lambda v: "No internet service" if no_net else v  # noqa: E731
customer = pd.DataFrame([{
    "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "gender": gender, "Partner": partner, "Dependents": dependents,
    "PhoneService": phone,
    "MultipleLines": "No phone service" if phone == "No" else multiple,
    "InternetService": internet,
    "OnlineSecurity": addon(security), "OnlineBackup": addon(backup),
    "DeviceProtection": addon(protection), "TechSupport": addon(support),
    "StreamingTV": addon(tv), "StreamingMovies": addon(movies),
    "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
}])[ALL_FEATURES]

# ---------- Predict ----------
score = float(model.predict_proba(customer)[:, 1][0])
rank = float(np.searchsorted(train_scores, score) / len(train_scores))
contact = score >= threshold

st.divider()
if contact:
    st.error("**Decision: contact this customer with a retention offer.**")
else:
    st.success("**Decision: no action needed.**")

c1, c2, c3 = st.columns(3)
c1.metric("Risk score", f"{score:.2f}")
c2.metric("Threshold", f"{threshold:.2f}")
c3.metric("Riskier than", f"{rank:.0%} of customers",
          help="Share of training customers with a lower risk score.")

st.info(
    "**How to read the score:** it ranks customers by risk; it is **not a calibrated probability**. "
    f"A score of {score:.2f} does not mean a {score:.0%} chance of leaving. "
    "Use the decision and the ranking, not the number itself."
)

if tenure > 0 and abs(total - tenure * monthly) > 0.5 * tenure * monthly:
    st.warning(f"Total charges look unusual for this tenure (tenure x monthly = "
               f"${tenure * monthly:,.0f}). Check the input.")

with st.expander("Limitations"):
    st.markdown(
        f"""
- The threshold ({threshold:.2f}) is low on purpose: a missed churner is assumed to cost
  {info.get('cost_fn', 5)}x more than an unneeded offer, so the model prefers false alarms.
  If the real costs differ, the threshold should be chosen again.
- The model was trained on one snapshot of one (sample) telecom company. It may not hold for other
  companies, other time periods, or after changes in prices or contracts.
- The score shows association, not cause: it does not say *why* a customer will leave or
  which offer will keep them.
- Inputs outside the training ranges (for example tenure above 72 months) are not supported.
"""
    )