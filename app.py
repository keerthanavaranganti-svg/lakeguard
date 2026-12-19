import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="LakeGuard AI",
    page_icon="🌊",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.main {
    background-color: #f0f8ff;
}
h1 {
    color: #087e8b;
}
h2, h3 {
    color: #075985;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------

st.title("🌊 LakeGuard AI")
st.subheader("Smart Lake Water Quality Monitoring System")

st.write(
    "Monitor water quality, identify possible pollution "
    "and explore water quality trends."
)

st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("🌊 LakeGuard AI")
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Water Analysis", "History", "About"]
)

# ---------------- DEMO MODEL ----------------

@st.cache_resource
def train_demo_model():

    np.random.seed(42)

    good = np.column_stack([
        np.random.uniform(6.5, 8.5, 100),
        np.random.uniform(5, 10, 100),
        np.random.uniform(0, 5, 100),
        np.random.uniform(15, 30, 100)
    ])

    moderate = np.column_stack([
        np.random.uniform(6, 9, 100),
        np.random.uniform(3, 6, 100),
        np.random.uniform(5, 12, 100),
        np.random.uniform(20, 35, 100)
    ])

    poor = np.column_stack([
        np.random.uniform(3, 11, 100),
        np.random.uniform(0, 4, 100),
        np.random.uniform(12, 30, 100),
        np.random.uniform(25, 40, 100)
    ])

    X = np.vstack([good, moderate, poor])

    y = np.array(
        ["Good"] * 100 +
        ["Moderate"] * 100 +
        ["Poor"] * 100
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    return model


model = train_demo_model()

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("📊 Water Quality Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("System", "Online")
    col2.metric("Monitoring", "Enabled")
    col3.metric("AI Model", "Demo model")

    st.info(
        "Enter water readings in Water Analysis "
        "to generate a quality prediction."
    )

    st.subheader("Monitoring Parameters")

    st.write("""
    - pH level
    - Dissolved oxygen
    - Turbidity
    - Water temperature
    """)

# ---------------- WATER ANALYSIS ----------------

elif page == "Water Analysis":

    st.header("💧 Water Quality Analysis")

    lake_name = st.text_input(
        "Lake Name",
        "Hussain Sagar"
    )

    location = st.text_input(
        "Location",
        "Hyderabad"
    )

    col1, col2 = st.columns(2)

    with col1:

        ph = st.number_input(
            "pH Value",
            0.0, 14.0, 7.0
        )

        oxygen = st.number_input(
            "Dissolved Oxygen (mg/L)",
            0.0, 20.0, 6.0
        )

    with col2:

        turbidity = st.number_input(
            "Turbidity (NTU)",
            0.0, 100.0, 3.0
        )

        temperature = st.number_input(
            "Temperature (°C)",
            0.0, 60.0, 25.0
        )

    if st.button("🔍 Predict Water Quality"):

        values = np.array([[
            ph, oxygen, turbidity, temperature
        ]])

        prediction = model.predict(values)[0]

        probabilities = model.predict_proba(values)[0]

        confidence = max(probabilities) * 100

        st.session_state.history.append({
            "Lake": lake_name,
            "Location": location,
            "pH": ph,
            "Oxygen": oxygen,
            "Turbidity": turbidity,
            "Temperature": temperature,
            "Prediction": prediction
        })

        st.subheader("Prediction Result")

        if prediction == "Good":
            st.success("🟢 Predicted Water Quality: GOOD")

        elif prediction == "Moderate":
            st.warning("🟡 Predicted Water Quality: MODERATE")

        else:
            st.error("🔴 Predicted Water Quality: POOR")

        st.metric(
            "Demo model confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence is from a synthetic demonstration model, "
            "not a validated real-world probability."
        )

        st.subheader("⚠️ Parameter Alerts")

        alerts = []

        if ph < 6.5 or ph > 8.5:
            alerts.append("pH outside illustrative range")

        if oxygen < 5:
            alerts.append("Low dissolved oxygen")

        if turbidity > 5:
            alerts.append("High turbidity")

        if temperature > 35:
            alerts.append("High water temperature")

        if alerts:
            for alert in alerts:
                st.warning(alert)
        else:
            st.success("No alerts from the selected demo rules.")

        st.subheader("📈 Water Parameters")

        chart_data = pd.DataFrame({
            "Parameter": [
                "pH",
                "Dissolved Oxygen",
                "Turbidity",
                "Temperature"
            ],
            "Value": [
                ph,
                oxygen,
                turbidity,
                temperature
            ]
        })

        st.bar_chart(
            chart_data.set_index("Parameter")
        )

        st.subheader("💡 Recommendations")

        if ph < 6.5 or ph > 8.5:
            st.write("• Investigate pH changes.")

        if oxygen < 5:
            st.write("• Investigate possible oxygen depletion.")

        if turbidity > 5:
            st.write("• Investigate suspended particles.")

        if temperature > 35:
            st.write("• Monitor temperature changes.")

        if not alerts:
            st.write("• Continue regular monitoring.")

        st.info(
            "This is an educational demonstration. "
            "Do not use its prediction to certify water as safe. "
            "Confirm results through laboratory testing."
        )

# ---------------- HISTORY ----------------

elif page == "History":

    st.header("📚 Water Monitoring History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download History CSV",
            csv,
            "lakeguard_history.csv",
            "text/csv"
        )

        if st.button("Clear History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No readings available yet. Perform a water analysis first.")

# ---------------- ABOUT ----------------

elif page == "About":

    st.header("ℹ️ About LakeGuard AI")

    st.write("""
    LakeGuard AI is an educational smart lake monitoring
    prototype designed to demonstrate water quality analysis.

    Main features:

    1. Water quality monitoring
    2. Demonstration ML prediction
    3. Pollution parameter alerts
    4. Data visualization
    5. Monitoring history
    6. CSV report download
    """)

    st.success("Developed using Python and Streamlit.")

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "LakeGuard AI | Smart Lake Water Quality Monitoring System"
)