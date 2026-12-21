import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Customer Retention Intelligence",
    layout="wide"
)

df = pd.read_csv(BASE_DIR / "data/customers_cleaned.csv")

artifact = joblib.load(BASE_DIR / "models/churn_model.joblib")

model = artifact["model"]
threshold = artifact["threshold"]

st.title("Customer Retention Intelligence")
st.caption("Customer Analytics & Machine Learning")

total = len(df)
lost = (df["Churn"] == "Yes").sum()
retained = total - lost

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total:,}")
col2.metric("Retained Customers", f"{retained:,}")
col3.metric("Lost Customers", f"{lost:,}")
col4.metric("Churn Rate", f"{lost / total * 100:.2f}%")

import plotly.express as px

st.divider()
st.subheader("Customer Analytics")

left, right = st.columns(2)

churn_counts = df["Churn"].value_counts().reset_index()
churn_counts.columns = ["Churn", "Customers"]

fig1 = px.pie(
    churn_counts,
    names="Churn",
    values="Customers",
    title="Customer Retention Breakdown",
    hole=0.5,
    color="Churn",
    color_discrete_map={"No": "#22c55e", "Yes": "#ef4444"}
)

left.plotly_chart(fig1)

contract = df.groupby("Contract")["Churn"].apply(
    lambda x: (x == "Yes").mean() * 100
).reset_index(name="Churn Rate (%)")

fig2 = px.bar(
    contract,
    x="Contract",
    y="Churn Rate (%)",
    title="Churn Rate by Contract",
    color="Contract"
)

right.plotly_chart(fig2)

st.divider()
st.subheader("Customer Churn Risk Predictor")

customer_id = st.selectbox(
    "Select a customer",
    df["customerID"].tolist()
)

customer = df[df["customerID"] == customer_id]

features = customer.drop(columns=["customerID", "Churn"])

if st.button("Predict Churn Risk"):

    probability = model.predict_proba(features)[0, 1]

    st.metric("Estimated Churn Probability", f"{probability:.2%}")

    st.progress(float(probability))

    if probability >= threshold:
        st.warning("Customer flagged for retention review.")
    else:
        st.success("Customer below the risk threshold.")

st.caption("Demonstration using historical sample customer data.")

st.divider()
st.subheader("Machine Learning Performance")

a, b, c, d = st.columns(4)

a.metric("Test Accuracy", "75%")
b.metric("Churn Recall", "75%")
c.metric("F1 Score", "0.62")
d.metric("ROC AUC", "0.842")

left, right = st.columns(2)

left.image(str(BASE_DIR / "reports/confusion_matrix.png"))
right.image(str(BASE_DIR / "reports/feature_importance.png"))

st.caption(
    "Performance measured on 1,409 held-out customers. "
    "Individual predictions are demonstrations on historical data."
)