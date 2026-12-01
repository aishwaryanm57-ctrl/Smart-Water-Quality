import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import os
from datetime import datetime


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Smart Water Quality Prediction",
    page_icon="💧",
    layout="wide"
)


# =========================================================
# SESSION STATE
# =========================================================

if "simulation_running" not in st.session_state:
    st.session_state.simulation_running = False

if "reading" not in st.session_state:
    st.session_state.reading = None


# =========================================================
# FILE PATHS
# =========================================================

MODEL_PATH = "water_quality_model.pkl"

DATASET_PATH = "dataset/water_quality.csv"

LIVE_DATA_PATH = "dataset/live_sensor_data.csv"


# =========================================================
# LOAD MODEL
# =========================================================

try:

    model = joblib.load(MODEL_PATH)

except Exception as e:

    st.error(
        f"❌ Could not load AI model: {e}"
    )

    st.stop()


# =========================================================
# GENERATE IoT READING
# =========================================================

def generate_sensor_reading():

    ph = np.random.uniform(
        5.0,
        9.0
    )

    tds = np.random.uniform(
        100,
        1200
    )

    turbidity = np.random.uniform(
        0.5,
        20.0
    )

    temperature = np.random.uniform(
        20,
        35
    )

    timestamp = datetime.now()

    return {
        "Timestamp": timestamp,
        "pH": ph,
        "TDS": tds,
        "Turbidity": turbidity,
        "Temperature": temperature
    }


# =========================================================
# SAVE LIVE READING
# =========================================================

def save_live_reading(reading):

    os.makedirs(
        "dataset",
        exist_ok=True
    )

    new_row = pd.DataFrame([reading])

    if os.path.exists(LIVE_DATA_PATH):

        try:

            old_data = pd.read_csv(
                LIVE_DATA_PATH
            )

            old_data["Timestamp"] = pd.to_datetime(
                old_data["Timestamp"],
                errors="coerce"
            )

            combined = pd.concat(
                [
                    old_data,
                    new_row
                ],
                ignore_index=True
            )

        except Exception:

            combined = new_row

    else:

        combined = new_row


    # Keep only latest 100 readings

    combined = combined.tail(
        100
    )


    combined.to_csv(
        LIVE_DATA_PATH,
        index=False
    )


# =========================================================
# GENERATE INITIAL READING
# =========================================================

if st.session_state.reading is None:

    st.session_state.reading = generate_sensor_reading()

    save_live_reading(
        st.session_state.reading
    )


# =========================================================
# TITLE
# =========================================================

st.markdown(
    """
    <h1 style="font-size:42px;">
    💧 Smart Water Quality Prediction System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    **AI + IoT Software Simulation for Real-Time Water Quality
    Monitoring and Predictive Analysis**
    """
)

st.divider()


# =========================================================
# IoT CONTROL PANEL
# =========================================================

st.subheader(
    "🎛️ IoT Simulation Control"
)


control1, control2, control3 = st.columns(3)


with control1:

    if st.session_state.simulation_running:

        if st.button(
            "🔴 Stop Simulation",
            width="stretch"
        ):

            st.session_state.simulation_running = False

            st.rerun()

    else:

        if st.button(
            "🟢 Start Simulation",
            width="stretch"
        ):

            st.session_state.simulation_running = True

            st.rerun()


with control2:

    if st.button(
        "🎲 Generate New Reading",
        width="stretch"
    ):

        st.session_state.reading = generate_sensor_reading()

        save_live_reading(
            st.session_state.reading
        )

        st.rerun()


with control3:

    if st.session_state.simulation_running:

        st.success(
            "🟢 Simulation RUNNING"
        )

    else:

        st.info(
            "🔴 Simulation STOPPED"
        )


# =========================================================
# AUTOMATIC SIMULATION
# =========================================================

if st.session_state.simulation_running:

    st.session_state.reading = generate_sensor_reading()

    save_live_reading(
        st.session_state.reading
    )


# =========================================================
# CURRENT READING
# =========================================================

reading = st.session_state.reading


ph = float(
    reading["pH"]
)

tds = float(
    reading["TDS"]
)

turbidity = float(
    reading["Turbidity"]
)

temperature = float(
    reading["Temperature"]
)

timestamp = reading["Timestamp"]


# =========================================================
# IoT SENSOR DISPLAY
# =========================================================

st.divider()

st.subheader(
    "📡 Live IoT Sensor Readings"
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "pH",
        f"{ph:.2f}"
    )

    st.metric(
        "TDS",
        f"{tds:.2f} ppm"
    )


with col2:

    st.metric(
        "Turbidity",
        f"{turbidity:.2f} NTU"
    )

    st.metric(
        "Temperature",
        f"{temperature:.2f} °C"
    )


st.caption(
    f"🕒 Last sensor reading: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}"
)


# =========================================================
# AI PREDICTION
# =========================================================

st.divider()

st.subheader(
    "🤖 AI Water Quality Prediction"
)


input_data = pd.DataFrame({

    "pH": [ph],

    "TDS": [tds],

    "Turbidity": [turbidity],

    "Temperature": [temperature]

})


prediction = model.predict(
    input_data
)[0]


probabilities = model.predict_proba(
    input_data
)[0]


classes = model.classes_


confidence = (
    max(probabilities) * 100
)


prediction_col, confidence_col = st.columns(2)


with prediction_col:

    if prediction == "Good":

        st.success(
            "🟢 WATER QUALITY: GOOD"
        )

    elif prediction == "Moderate":

        st.warning(
            "🟡 WATER QUALITY: MODERATE"
        )

    else:

        st.error(
            "🔴 WATER QUALITY: POOR"
        )


with confidence_col:

    st.metric(
        "AI Confidence",
        f"{confidence:.2f}%"
    )


# =========================================================
# PROBABILITIES
# =========================================================

st.write(
    "### 📊 AI Prediction Probabilities"
)


prob_cols = st.columns(
    len(classes)
)


for i, quality in enumerate(classes):

    probability = probabilities[i] * 100

    with prob_cols[i]:

        if quality == "Good":

            st.metric(
                "🟢 Good",
                f"{probability:.2f}%"
            )

        elif quality == "Moderate":

            st.metric(
                "🟡 Moderate",
                f"{probability:.2f}%"
            )

        else:

            st.metric(
                "🔴 Poor",
                f"{probability:.2f}%"
            )


# =========================================================
# ALERT
# =========================================================

if prediction == "Poor":

    st.error(
        "🚨 ALERT: Poor water-quality pattern detected!"
    )

elif prediction == "Moderate":

    st.warning(
        "⚠️ CAUTION: Moderate water-quality pattern detected."
    )

else:

    st.success(
        "✅ Current water-quality prediction is Good."
    )


# =========================================================
# WATER QUALITY SCORE
# =========================================================

st.divider()

st.subheader(
    "💯 Water Quality Score"
)


score = 100


if ph < 6.5 or ph > 8.5:

    score -= 25


if tds > 500:

    score -= 25


if tds > 800:

    score -= 15


if turbidity > 5:

    score -= 20


if turbidity > 10:

    score -= 15


if temperature < 20 or temperature > 35:

    score -= 10


score = max(
    0,
    min(100, score)
)


score_col1, score_col2 = st.columns(2)


with score_col1:

    st.metric(
        "Overall Quality Score",
        f"{score}/100"
    )


with score_col2:

    if score >= 80:

        st.success(
            "🟢 Good Quality Score"
        )

    elif score >= 50:

        st.warning(
            "🟡 Moderate Quality Score"
        )

    else:

        st.error(
            "🔴 Poor Quality Score"
        )


# =========================================================
# SENSOR STATUS
# =========================================================

st.divider()

st.subheader(
    "📊 Sensor Parameter Status"
)


status1, status2 = st.columns(2)


with status1:

    if 6.5 <= ph <= 8.5:

        st.success(
            f"pH: {ph:.2f} — Normal"
        )

    else:

        st.error(
            f"pH: {ph:.2f} — Outside configured range"
        )


    if tds <= 500:

        st.success(
            f"TDS: {tds:.2f} ppm — Normal"
        )

    else:

        st.error(
            f"TDS: {tds:.2f} ppm — High"
        )


with status2:

    if turbidity <= 5:

        st.success(
            f"Turbidity: {turbidity:.2f} NTU — Normal"
        )

    else:

        st.error(
            f"Turbidity: {turbidity:.2f} NTU — High"
        )


    if 20 <= temperature <= 35:

        st.success(
            f"Temperature: {temperature:.2f} °C — Normal"
        )

    else:

        st.warning(
            f"Temperature: {temperature:.2f} °C — Outside range"
        )


# =========================================================
# LOAD LIVE DATA
# =========================================================

try:

    live_data = pd.read_csv(
        LIVE_DATA_PATH
    )

    live_data["Timestamp"] = pd.to_datetime(
        live_data["Timestamp"],
        errors="coerce"
    )

except Exception:

    live_data = pd.DataFrame()


# =========================================================
# LIVE TRENDS
# =========================================================

if not live_data.empty:

    st.divider()

    st.subheader(
        "📈 Live Water Quality Trends"
    )


    chart_data = live_data.tail(
        50
    )


    # -----------------------------------------------------
    # pH
    # -----------------------------------------------------

    fig_ph = go.Figure()


    fig_ph.add_trace(
        go.Scatter(
            x=chart_data["Timestamp"],
            y=chart_data["pH"],
            mode="lines+markers",
            name="pH"
        )
    )


    fig_ph.update_layout(
        title="pH Trend",
        xaxis_title="Time",
        yaxis_title="pH",
        height=400
    )


    st.plotly_chart(
        fig_ph,
        width="stretch"
    )


    # -----------------------------------------------------
    # TDS
    # -----------------------------------------------------

    fig_tds = go.Figure()


    fig_tds.add_trace(
        go.Scatter(
            x=chart_data["Timestamp"],
            y=chart_data["TDS"],
            mode="lines+markers",
            name="TDS"
        )
    )


    fig_tds.update_layout(
        title="TDS Trend",
        xaxis_title="Time",
        yaxis_title="TDS (ppm)",
        height=400
    )


    st.plotly_chart(
        fig_tds,
        width="stretch"
    )


    # -----------------------------------------------------
    # TURBIDITY
    # -----------------------------------------------------

    fig_turbidity = go.Figure()


    fig_turbidity.add_trace(
        go.Scatter(
            x=chart_data["Timestamp"],
            y=chart_data["Turbidity"],
            mode="lines+markers",
            name="Turbidity"
        )
    )


    fig_turbidity.update_layout(
        title="Turbidity Trend",
        xaxis_title="Time",
        yaxis_title="Turbidity (NTU)",
        height=400
    )


    st.plotly_chart(
        fig_turbidity,
        width="stretch"
    )


    # -----------------------------------------------------
    # TEMPERATURE
    # -----------------------------------------------------

    fig_temperature = go.Figure()


    fig_temperature.add_trace(
        go.Scatter(
            x=chart_data["Timestamp"],
            y=chart_data["Temperature"],
            mode="lines+markers",
            name="Temperature"
        )
    )


    fig_temperature.update_layout(
        title="Temperature Trend",
        xaxis_title="Time",
        yaxis_title="Temperature (°C)",
        height=400
    )


    st.plotly_chart(
        fig_temperature,
        width="stretch"
    )


# =========================================================
# AI MODEL PERFORMANCE
# =========================================================

st.divider()

st.subheader(
    "🧠 AI Model Performance"
)


try:

    dataset = pd.read_csv(
        DATASET_PATH
    )


    features = [
        "pH",
        "TDS",
        "Turbidity",
        "Temperature"
    ]


    X = dataset[features]

    y = dataset["Quality"]


    from sklearn.model_selection import train_test_split

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report
    )


    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )


    predictions = model.predict(
        X_test
    )


    accuracy = accuracy_score(
        y_test,
        predictions
    )


    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )


    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )


    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )


    metric1, metric2, metric3, metric4 = st.columns(4)


    with metric1:

        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )


    with metric2:

        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )


    with metric3:

        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )


    with metric4:

        st.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )


    # =====================================================
    # CLASSIFICATION REPORT
    # =====================================================

    st.write(
        "### 📋 Classification Report"
    )


    report = classification_report(

        y_test,

        predictions,

        output_dict=True,

        zero_division=0

    )


    report_df = pd.DataFrame(
        report
    ).transpose()


    st.dataframe(
        report_df.round(3),
        width="stretch"
    )


    # =====================================================
    # CONFUSION MATRIX
    # =====================================================

    st.write(
        "### 🔢 Confusion Matrix"
    )


    cm = confusion_matrix(

        y_test,

        predictions,

        labels=model.classes_

    )


    fig_cm = go.Figure(

        data=go.Heatmap(

            z=cm,

            x=model.classes_,

            y=model.classes_,

            text=cm,

            texttemplate="%{text}"

        )

    )


    fig_cm.update_layout(

        title="AI Model Confusion Matrix",

        xaxis_title="Predicted",

        yaxis_title="Actual",

        height=500

    )


    st.plotly_chart(
        fig_cm,
        width="stretch"
    )


    # =====================================================
    # FEATURE IMPORTANCE
    # =====================================================

    st.write(
        "### ⭐ Feature Importance"
    )


    importance_df = pd.DataFrame({

        "Feature": features,

        "Importance":
            model.feature_importances_

    })


    importance_df = importance_df.sort_values(
        "Importance",
        ascending=True
    )


    fig_importance = go.Figure()


    fig_importance.add_trace(

        go.Bar(

            x=importance_df["Importance"],

            y=importance_df["Feature"],

            orientation="h"

        )

    )


    fig_importance.update_layout(

        title="IoT Parameter Importance",

        xaxis_title="Importance",

        yaxis_title="Parameter",

        height=400

    )


    st.plotly_chart(
        fig_importance,
        width="stretch"
    )


except Exception as e:

    st.warning(
        f"Could not calculate model performance: {e}"
    )


# =========================================================
# RECENT READINGS
# =========================================================

st.divider()

st.subheader(
    "📋 Recent IoT Readings"
)


if not live_data.empty:

    st.dataframe(

        live_data.tail(10).sort_values(

            "Timestamp",

            ascending=False

        ),

        width="stretch",

        hide_index=True

    )


# =========================================================
# SYSTEM STATUS
# =========================================================

st.divider()

st.subheader(
    "🟢 System Status"
)


system1, system2, system3 = st.columns(3)


with system1:

    if st.session_state.simulation_running:

        st.success(
            "📡 IoT Simulation: RUNNING"
        )

    else:

        st.info(
            "📡 IoT Simulation: STOPPED"
        )


with system2:

    st.success(
        "🤖 AI Model: ACTIVE"
    )


with system3:

    st.success(
        "📊 Dashboard: ACTIVE"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "💧 Smart Water Quality Prediction System | "
    "AI + IoT Software Simulation | "
    "Random Forest Machine Learning | "
    "Predictive Analysis"
)