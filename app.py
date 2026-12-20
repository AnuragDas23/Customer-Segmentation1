
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model and scaler
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# Customer segment names
segments = {
    0: "Average Customers",
    1: "Premium Customers",
    2: "High-Spending Customers",
    3: "Careful Spenders",
    4: "Budget-Conscious Customers"
}

# Page configuration
st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="centered"
)

# Application heading
st.title("🛍️ Customer Segmentation System")

st.write(
    "AI-powered customer classification "
    "using K-Means Clustering."
)

st.divider()

# Input section
st.subheader("Enter Customer Details")

income = st.number_input(
    "Annual Income (in $1000)",
    min_value=0.0,
    max_value=200.0,
    value=50.0
)

spending = st.slider(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=50
)

# Prediction button
if st.button("Predict Customer Segment", type="primary"):

    # Prepare input
    new_customer = pd.DataFrame(
        [[income, spending]],
        columns=[
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    )

    # Scale input
    scaled_customer = scaler.transform(new_customer)

    # Predict cluster
    cluster = int(kmeans.predict(scaled_customer)[0])

    # Display result
    st.success("Prediction Completed!")

    st.subheader("Customer Analysis")

    st.metric("Customer Cluster", cluster)

    st.markdown(
        f"### Customer Category: {segments[cluster]}"
    )

    # Business recommendation
    recommendations = {
        0: "Offer regular loyalty programs and seasonal promotions.",
        1: "Offer premium products, exclusive deals and VIP rewards.",
        2: "Provide attractive offers and personalized promotions.",
        3: "Use targeted marketing and personalized product offers.",
        4: "Provide affordable products and discount campaigns."
    }

    st.info(
        "Business Recommendation: "
        + recommendations[cluster]
    )

st.divider()

st.caption(
    "Developed using Python, Scikit-learn and K-Means Clustering."
)
