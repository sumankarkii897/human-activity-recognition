import streamlit as st
import pandas as pd
import joblib

# Load model, scaler, and feature names
model = joblib.load("HAR_model.pkl")
scaler = joblib.load("HAR_scaler.pkl")
feature_names = joblib.load("HAR_features.pkl")  # saved during training

st.title("Human Activity Recognition (HAR)")

st.subheader("Enter sensor values (for demo, only a few features are required)")

# For demo, let's take the first 5 features from the dataset
demo_features = feature_names[:5]
user_input = []

for f in demo_features:
    val = st.number_input(f"Enter value for {f}", value=0.0)
    user_input.append(val)

# Create a dictionary with all features
input_dict = {col: 0.0 for col in feature_names}

# Update demo feature values with user input
for i, f in enumerate(demo_features):
    input_dict[f] = user_input[i]

# Convert to DataFrame
input_df = pd.DataFrame([input_dict])

# Scale the input
input_scaled = scaler.transform(input_df)

# Predict button
if st.button("Predict Activity"):
    prediction = model.predict(input_scaled)
    st.success(f"Predicted Activity: {prediction[0]}")
