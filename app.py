import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --------------------------
# Load all required files
# --------------------------
rf_model = joblib.load("sleep_disorder_random_forest_model.pkl")
scaler = joblib.load("scaler.pkl")
le_dict = joblib.load("le_dict.pkl")
target_le = joblib.load("target_label_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

# --------------------------
# Streamlit Configuration
# --------------------------
st.set_page_config(page_title="Sleep Disorder Prediction", layout="centered")
st.markdown(
    """
    <h1 style='text-align: center; color: #4C72B0;'>😴 Sleep Disorder Prediction</h1>
    <p style='text-align: center;'>Predict whether a person is likely to have 
    <b>Insomnia</b>, <b>Sleep Apnea</b>, or <b>No Disorder</b>.</p>
    <hr>
    """, unsafe_allow_html=True
)

# --------------------------
# Input Section (Two Columns)
# --------------------------
st.subheader("🧾 Enter Details Below")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("👫 Gender", le_dict["Gender"].classes_)
    occupation = st.selectbox("💼 Occupation", le_dict["Occupation"].classes_)
    bmi_category = st.selectbox("⚖️ BMI Category", le_dict["BMI Category"].classes_)
    age = st.number_input("🎂 Age", 10, 100, 25)
    sleep_duration = st.number_input("🛌 Sleep Duration (hours)", 2.0, 12.0, 7.0, step=0.5)
    quality_of_sleep = st.slider("⭐ Quality of Sleep (1–10)", 1, 10, 7)

with col2:
    stress_level = st.slider("😰 Stress Level (1–10)", 1, 10, 5)
    physical_activity_level = st.slider("🏃 Physical Activity Level (1–10)", 1, 10, 5)
    heart_rate = st.number_input("❤️ Heart Rate (bpm)", 40, 120, 75)
    daily_steps = st.number_input("🚶 Daily Steps", 1000, 20000, 5000, step=500)
    upper_bp = st.number_input("⬆️ Upper BP (mmHg)", 80, 180, 120)
    lower_bp = st.number_input("⬇️ Lower BP (mmHg)", 50, 120, 80)

# --------------------------
# Prediction Button
# --------------------------
if st.button("🔍 Predict Sleep Disorder"):
    # Create input DataFrame
    input_dict = {
        "Gender": [gender],
        "Age": [age],
        "Occupation": [occupation],
        "Sleep Duration": [sleep_duration],
        "Quality of Sleep": [quality_of_sleep],
        "Stress Level": [stress_level],
        "Physical Activity Level": [physical_activity_level],
        "Heart Rate": [heart_rate],
        "Daily Steps": [daily_steps],
        "BMI Category": [bmi_category],
        "upper bp": [upper_bp],
        "lower bp": [lower_bp],
    }

    input_df = pd.DataFrame(input_dict)

    # Encode categorical columns
    for col in ["Gender", "Occupation", "BMI Category"]:
        le = le_dict[col]
        input_df[col] = le.transform(input_df[col])

    # Ensure column order
    for col in feature_names:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_names]

    # --- Detect if model trained with scaler ---
    try:
        input_scaled = scaler.transform(input_df)
        pred_encoded = rf_model.predict(input_scaled)[0]
        probs = rf_model.predict_proba(input_scaled)[0]
    except Exception:
        pred_encoded = rf_model.predict(input_df)[0]
        probs = rf_model.predict_proba(input_df)[0]

    pred_label = target_le.inverse_transform([pred_encoded])[0]

    # --------------------------
    # Display Result
    # --------------------------
    st.markdown("---")
    st.markdown(
        f"""
        <div style='background-color: #f2f4f7; padding: 15px; border-radius: 10px; text-align: center;'>
        <h3>🩺 Predicted Sleep Disorder: <span style='color:#2E86C1;'>{pred_label}</span></h3>
        </div>
        """, unsafe_allow_html=True
    )

    # Interpretation message
    if pred_label == "No Disorder":
        st.info("✅ You seem to have a healthy sleep pattern. Keep maintaining it!")
    elif pred_label == "Insomnia":
        st.warning("⚠️ Possible Insomnia detected. Try improving your sleep quality and reducing stress.")
    else:
        st.error("🚨 Possible Sleep Apnea detected. Consider consulting a sleep specialist.")

    # --------------------------
    # Show Probability Chart
    # --------------------------
    fig, ax = plt.subplots(figsize=(6, 3))
    disorders = target_le.classes_
    ax.barh(disorders, probs, color=["#55A868", "#4C72B0", "#C44E52"])
    ax.set_xlabel("Prediction Probability")
    ax.set_xlim(0, 1)
    ax.set_title("Model Confidence Levels")
    st.pyplot(fig)

    prob_df = pd.DataFrame({
        "Sleep Disorder": disorders,
        "Probability": np.round(probs, 3)
    })
    st.dataframe(prob_df.set_index("Sleep Disorder"))

# --------------------------
# Footer
# --------------------------
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:gray;'>Developed by <b>Rishit Shah</b> | © 2025 Sleep Health Analytics</p>",
    unsafe_allow_html=True
)
