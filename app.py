import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --- 1. PAGE SETUP & TITLE ---
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("Student Performance Prediction App")
st.write("Adjust the features below to predict the student's final Performance Index.")

# --- 2. LOAD YOUR SAVED PICKLE MODEL ---
@st.cache_resource  
def load_saved_model():
    return pickle.load(open('Student Performance_model.sav', 'rb')) 

try:
    model = load_saved_model()
except FileNotFoundError:
    st.error("⚠️ Model file not found! Make sure 'Student Performance_model.sav' is in the same folder.")
    st.stop()

# --- 3. CREATE INTERACTIVE USER INPUTS ---
st.markdown("###  Enter Student Metrics")

col1, col2 = st.columns(2)

with col1:
    hours_studied = st.slider("Hours Studied", min_value=1, max_value=10, value=5, step=1)
    sleep_hours = st.slider("Sleep Hours", min_value=4, max_value=10, value=7, step=1)

with col2:
    previous_score = st.number_input("Previous Test Score", min_value=40, max_value=100, value=75, step=1)
    papers_practiced = st.slider("Sample Question Papers Practiced", min_value=0, max_value=10, value=3, step=1)

# --- 4. PREPROCESS INTERFACE DATA AS DATAFRAME ---
# We create a dictionary matching your Jupyter notebook's column names EXACTLY
input_dict = {
    'Hours Studied': [hours_studied],
    'Previous Scores': [previous_score],
    'Sleep Hours': [sleep_hours],
    'Sample Question Papers Practiced': [papers_practiced]
}

# Convert the dictionary into a Pandas DataFrame
input_df = pd.DataFrame(input_dict)

# --- 5. RUN PREDICTION ---
st.markdown("---")
if st.button("🚀 Calculate Predicted Score", type="primary"):
    # Pass the DataFrame instead of the raw array
    prediction = model.predict(input_df)
    
    # Extract the true scalar value to prevent NumPy formatting errors
    # Handles both flat arrays and multi-dimensional array outputs
    raw_score = prediction.item() if hasattr(prediction, "item") else prediction[0]
    
    # Bound the score realistically between 0 and 100
    final_score = max(0.0, min(100.0, float(raw_score)))
    
    # FIX: Calculate the missing score_difference variable
    score_difference = final_score - previous_score
    
    st.metric(
        label="Predicted Performance Index Score", 
        value=f"{final_score:.2f} / 100",
        delta=f"{score_difference:+.2f} compared to previous test" # Added '+' to show signs automatically
    )

    if final_score >= 75:
        st.success(" Outstanding! This combination of habits keeps the student in top academic standing.")
    elif final_score >= 50:
        st.info(" Solid standing. Boosting study hours or previous foundational scores will quickly lift this result.")
    else:
        st.warning("⚠️ Improvement needed. Consider optimizing sleep patterns and expanding targeted revision hours.")
