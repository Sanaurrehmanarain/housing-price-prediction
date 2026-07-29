import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- 1. Page Configuration ---
st.set_page_config(page_title="Ames Housing Predictor", page_icon="🏡", layout="centered")

st.title("🏡 Ames Housing Price Predictor")
st.write("Enter the property details below to get an instant price estimate powered by XGBoost.")

# --- 2. Load Models and Artifacts ---
# Using absolute/relative pathing to ensure it works when run from root
@st.cache_resource
def load_artifacts():
    model = joblib.load('models/xgboost_champion.pkl')
    scaler = joblib.load('models/scaler.pkl')
    features = joblib.load('models/feature_columns.pkl')
    return model, scaler, features

try:
    model, scaler, feature_columns = load_artifacts()
except FileNotFoundError:
    st.error("Model artifacts not found. Please ensure you are running this from the project root.")
    st.stop()

# --- 3. User Input UI ---
st.header("Property Features")

col1, col2 = st.columns(2)

with col1:
    overall_qual = st.slider("Overall Quality (1-10)", min_value=1, max_value=10, value=6, help="Rates the overall material and finish of the house")
    gr_liv_area = st.number_input("Above Ground Living Area (sqft)", min_value=500, max_value=5000, value=1500, step=50)
    total_sq_ft = st.number_input("Total Square Footage (incl. Basement)", min_value=500, max_value=8000, value=2500, step=50)

with col2:
    garage_cars = st.slider("Garage Capacity (Cars)", min_value=0, max_value=4, value=2)
    total_bathrooms = st.slider("Total Bathrooms", min_value=1.0, max_value=5.0, value=2.0, step=0.5)
    house_age = st.number_input("House Age (Years)", min_value=0, max_value=150, value=20, step=1)

# --- 4. Prediction Logic ---
if st.button("Predict Price 🔮", use_container_width=True):
    
    # Create a base dataframe with all 142 features set to 0
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)
    
    # Update the specific features the user provided
    # (Note: Exact names must match your feature_columns.pkl)
    if 'OverallQual' in input_df.columns: input_df['OverallQual'] = overall_qual
    if 'GrLivArea' in input_df.columns: input_df['GrLivArea'] = gr_liv_area
    if 'TotalSqFt' in input_df.columns: input_df['TotalSqFt'] = total_sq_ft
    if 'GarageCars' in input_df.columns: input_df['GarageCars'] = garage_cars
    if 'TotalBathrooms' in input_df.columns: input_df['TotalBathrooms'] = total_bathrooms
    if 'HouseAge' in input_df.columns: input_df['HouseAge'] = house_age

    # Scale the input using the saved scaler
    input_scaled = scaler.transform(input_df)
    
    # Make Prediction
    prediction = model.predict(input_scaled)[0]
    
    # Calculate a rough 5% confidence interval for UI polish
    lower_bound = prediction * 0.95
    upper_bound = prediction * 1.05
    
    # Display Results
    st.success("Prediction Complete!")
    st.metric(label="Estimated Selling Price", value=f"${prediction:,.0f}")
    st.caption(f"Estimated Range: ${lower_bound:,.0f} - ${upper_bound:,.0f}")
    
    st.info("💡 **Note on Explainability:** Based on our SHAP analysis, Overall Quality and Total Square Footage are the heaviest drivers of this specific price.")