import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load trained model and encoders
model = joblib.load("diet_recommendation_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")

# Streamlit page setup
st.set_page_config(page_title="Diet Recommendation System", page_icon="✨", layout="centered")

# --------- Custom Dark Theme Styling ----------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a, #1e293b);
    color: #f1f5f9;
}
h1, h2, h3 {
    color: #a5b4fc;
    text-align: center;
}
label, .stSelectbox label, .stSlider label, .stNumberInput label {
    color: #e0e7ff !important;
    font-weight: bold;
    font-size: 16px;
}
.stButton>button {
    background-color: #7c3aed;
    color: white;
    border-radius: 12px;
    padding: 0.6em 1.2em;
    font-size: 16px;
    font-weight: bold;
    transition: 0.3s;
}
.stButton>button:hover {
    background-color: #6d28d9;
}
</style>
""", unsafe_allow_html=True)

# --------- Helper Functions ----------
def calculate_bmi(weight, height):
    height_m = height / 100
    return round(weight / (height_m ** 2), 2)

def safe_encode(label, encoder):
    """Safely encode label (case-insensitive)."""
    label = label.strip().lower()
    label_map = {cls.lower(): cls for cls in encoder.classes_}
    if label in label_map:
        return encoder.transform([label_map[label]])[0]
    else:
        return encoder.transform([encoder.classes_[0]])[0]

# --------- Page Header ----------
st.markdown("<h1>✨ Smart Diet Recommendation System ✨</h1>", unsafe_allow_html=True)
st.write("### Get a personalized diet plan that matches your health goals.")

# --------- Inputs Section ----------
col1, col2 = st.columns(2)
with col1:
    age = st.slider("Enter Age", 10, 100, 25)
    gender = st.selectbox("Gender", ["Male", "Female"])
with col2:
    weight = st.number_input("Weight (kg)", 30.0, 150.0, 55.0)
    height = st.number_input("Height (cm)", 120.0, 210.0, 165.0)

bmi = calculate_bmi(weight, height)
st.markdown(f"<h4 style='text-align:center;color:#c7d2fe;'>Your BMI: {bmi}</h4>", unsafe_allow_html=True)

health_condition = st.selectbox("Health Condition", ["None", "Diabetes", "Heart", "Hypertension"])
goal = st.selectbox("Goal", ["Weight Gain", "Weight Loss", "Maintain Weight"])

# --------- Prepare Input for Model ----------
user_input = pd.DataFrame({
    'Age': [age],
    'Gender': [safe_encode(gender, label_encoders['Gender'])],
    'BMI': [bmi],
    'HealthCondition': [safe_encode(health_condition, label_encoders['HealthCondition'])],
    'Goal': [safe_encode(goal, label_encoders['Goal'])]
})

# --------- Predict Button ----------
if st.button("🥗 Recommend My Diet"):
    encoded_prediction = model.predict(user_input)[0]

    # Decode the predicted label into the actual food name
    recommended_food = label_encoders['RecommendedFood'].inverse_transform([encoded_prediction])[0]

    # --- Generate dynamic plan based on goal ---
    if goal.lower() == "weight loss":
        img = "https://upload.wikimedia.org/wikipedia/commons/6/64/Healthy_meal.jpg"
        color = "#0d9488"
        plan = """
        <h3>🥦 Weight Loss Plan</h3>
        <ul>
        <li>Focus on high-fiber, low-calorie meals like oats, fruits, and greens.</li>
        <li>Drink warm water before meals.</li>
        <li>Cut down on sugar and oil-rich foods.</li>
        </ul>
        """
    elif goal.lower() == "weight gain":
        img = "https://upload.wikimedia.org/wikipedia/commons/d/d5/High_calorie_foods.jpg"
        color = "#facc15"
        plan = """
        <h3>🍗 Weight Gain Plan</h3>
        <ul>
        <li>Increase calorie intake with rice, milk, nuts, and cheese.</li>
        <li>Eat 5–6 protein-rich meals daily.</li>
        <li>Include healthy fats like ghee, peanut butter, and dry fruits.</li>
        </ul>
        """
    else:
        img = "https://upload.wikimedia.org/wikipedia/commons/b/bb/Balanced_diet_chart.jpg"
        color = "#3b82f6"
        plan = """
        <h3>🍎 Balanced Diet Plan</h3>
        <ul>
        <li>Eat a mix of carbs, proteins, and fats.</li>
        <li>Include colorful veggies and fresh fruits.</li>
        <li>Keep hydrated with at least 2 liters of water daily.</li>
        </ul>
        """

    # --------- Display Output Beautifully ----------
    st.image(img, use_container_width=True)
    st.markdown(
        f"<div style='background-color:{color}33;padding:20px;border-radius:12px;color:white;'>{plan}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<h3 style='text-align:center;color:{color};margin-top:20px;'>🍽️ Recommended Food: {recommended_food}</h3>",
        unsafe_allow_html=True,
    )
    st.balloons()