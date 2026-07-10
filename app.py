import streamlit as st
import pandas as pd
import numpy as np
import pickle
import altair as alt

# --- 1. PAGE SETUP & MODERN ACCENTS ---
st.set_page_config(page_title="Student Performance Analytics", page_icon="🎓", layout="wide")

# Custom styling for a clean, professional cards look
st.markdown("""
    <style>
        @import url('https://googleapis.com');
        html, body, [data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif; }
        .main { background-color: #f8f9fa; }
        .stMetric { background-color: #ffffff; padding: 1.5rem; border-radius: 0.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.05); border: 1px solid #e9ecef; }
        div[data-testid="stBlock"] { background-color: #ffffff; padding: 1.5rem; border-radius: 0.5rem; border: 1px solid #e9ecef; }
    </style>
""", unsafe_allow_html=True)

st.title("🎓 Student Performance Analytics Portal")
st.markdown("Adjust student behavior metrics and academic history below to evaluate final index performance projection models.")
st.markdown("---")

# --- 2. LOAD YOUR SAVED PICKLE MODEL ---
@st.cache_resource
def load_saved_model():
    return pickle.load(open('Student Performance_model.sav', 'rb'))

try:
    model = load_saved_model()
except FileNotFoundError:
    st.error("⚠️ Model file not found! Make sure 'Student Performance_model.sav' is in the same folder.")
    st.stop()

# --- 3. CREATE INTERACTIVE USER INPUTS (Clean Split Layout) ---
left_col, right_col = st.columns([1, 1.2], gap="large")

with left_col:
    st.subheader("📊 Operational Metrics Input")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Academic Profile**")
        previous_score = st.number_input("Previous Test Score", min_value=40, max_value=100, value=75, step=1, help="Score achieved in last formal test.")
        papers_practiced = st.slider("Sample Papers Practiced", min_value=0, max_value=10, value=3, step=1, help="Number of simulated trial sets completed.")
        
    with col2:
        st.markdown("**Lifestyle Routine**")
        hours_studied = st.slider("Hours Studied / Day", min_value=1, max_value=10, value=5, step=1, help="Average routine daily study blocks.")
        sleep_hours = st.slider("Sleep Hours / Night", min_value=4, max_value=10, value=7, step=1, help="Nightly rest consistency benchmark.")

# --- 4. PREPROCESS INTERFACE DATA AS DATAFRAME ---
input_dict = {
    'Hours Studied': [hours_studied],
    'Previous Scores': [previous_score],
    'Sleep Hours': [sleep_hours],
    'Sample Question Papers Practiced': [papers_practiced]
}
input_df = pd.DataFrame(input_dict)

# --- 5. RUN PREDICTION & RENDER CHARTS ---
with right_col:
    st.subheader("🔮 Analytical Diagnostics")
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🚀 Calculate Predicted Score", type="primary", use_container_width=True):
        prediction = model.predict(input_df)
        raw_score = prediction.item() if hasattr(prediction, "item") else prediction
        final_score = max(0.0, min(100.0, float(raw_score)))
        score_difference = final_score - previous_score
        
        # Display Metric Output
        st.metric(
            label="Predicted Performance Index Score",
            value=f"{final_score:.2f} / 100",
            delta=f"{score_difference:+.2f} variance vs previous score"
        )
        
        # Feedback thresholds
        if final_score >= 75:
            st.success("🏆 **Outstanding!** This combination of habits keeps the student in top academic standing.")
        elif final_score >= 50:
            st.info("📈 **Solid standing.** Boosting study hours or previous foundational scores will quickly lift this result.")
        else:
            st.warning("⚠️ **Improvement needed.** Consider optimizing sleep patterns and expanding targeted revision hours.")
            
        st.markdown("#### 📊 Metric Benchmark Alignment")
        st.caption("Visual representation of this student's inputs against cohort normal metrics.")
        
        # Build comparison chart dataframe cleanly
        benchmarks = pd.DataFrame({
            "Metric Name": ["Hours Studied", "Previous Test Score", "Sleep Hours", "Sample Papers"],
            "Student Routine": [hours_studied, previous_score, sleep_hours, papers_practiced],
            "Cohort Average": [4.5, 68.0, 6.5, 4.0]
        }).melt(id_vars="Metric Name", var_name="Dataset Group", value_name="Value Scale")
        
        # Clean responsive interactive Altair visual chart
        chart = alt.Chart(benchmarks).mark_bar().encode(
            x=alt.X('Dataset Group:N', title=None, axis=alt.Axis(labels=True)),
            y=alt.Y('Value Scale:Q', title='Value Magnitude'),
            color=alt.Color('Dataset Group:N', scale=alt.Scale(domain=['Student Routine', 'Cohort Average'], range=['#2563eb', '#cbd5e1'])),
            column=alt.Column('Metric Name:N', title=None)
        ).properties(width=110, height=180).configure_view(stroke='transparent')
        
        st.altair_chart(chart, use_container_width=False)
    else:
        st.info("💡 Adjust behavior values on the left pane and hit the calculation trigger above to generate the metrics panel.")
