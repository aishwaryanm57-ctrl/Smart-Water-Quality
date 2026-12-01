import random
import time
import os
import joblib
import pandas as pd
from datetime import datetime


# -----------------------------------------
# Load AI model
# -----------------------------------------

model = joblib.load("water_quality_model.pkl")


# -----------------------------------------
# File for simulated IoT data
# -----------------------------------------

data_folder = "dataset"
os.makedirs(data_folder, exist_ok=True)

live_file = os.path.join(
    data_folder,
    "live_sensor_data.csv"
)


# -----------------------------------------
# Create file if it doesn't exist
# -----------------------------------------

if not os.path.exists(live_file):

    columns = [
        "Timestamp",
        "pH",
        "TDS",
        "Turbidity",
        "Temperature",
        "Quality",
        "Confidence"
    ]

    pd.DataFrame(columns=columns).to_csv(
        live_file,
        index=False
    )


print("======================================")
print("💧 SMART WATER QUALITY IoT SIMULATOR")
print("======================================")
print("Simulated sensors are running...")
print("Press CTRL + C to stop.\n")


# -----------------------------------------
# Continuous sensor simulation
# -----------------------------------------

while True:

    # Simulate sensor readings
    ph = round(random.uniform(5.0, 9.0), 2)

    tds = round(
        random.uniform(100, 1200),
        2
    )

    turbidity = round(
        random.uniform(0.5, 20.0),
        2
    )

    temperature = round(
        random.uniform(20, 35),
        2
    )


    # -------------------------------------
    # Prepare AI input
    # -------------------------------------

    sensor_data = pd.DataFrame([{
        "pH": ph,
        "TDS": tds,
        "Turbidity": turbidity,
        "Temperature": temperature
    }])


    # -------------------------------------
    # AI prediction
    # -------------------------------------

    prediction = model.predict(
        sensor_data
    )[0]

    probabilities = model.predict_proba(
        sensor_data
    )[0]

    confidence = max(probabilities) * 100


    # -------------------------------------
    # Timestamp
    # -------------------------------------

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


    # -------------------------------------
    # Create reading
    # -------------------------------------

    new_data = pd.DataFrame([{
        "Timestamp": timestamp,
        "pH": ph,
        "TDS": tds,
        "Turbidity": turbidity,
        "Temperature": temperature,
        "Quality": prediction,
        "Confidence": round(confidence, 2)
    }])


    # -------------------------------------
    # Save reading
    # -------------------------------------

    new_data.to_csv(
        live_file,
        mode="a",
        header=False,
        index=False
    )


    # -------------------------------------
    # Display reading
    # -------------------------------------

    print("--------------------------------------")
    print(f"Time         : {timestamp}")
    print(f"pH           : {ph}")
    print(f"TDS          : {tds} ppm")
    print(f"Turbidity    : {turbidity} NTU")
    print(f"Temperature  : {temperature} °C")
    print(f"Water Quality: {prediction}")
    print(f"Confidence   : {confidence:.2f}%")
    print("--------------------------------------")


    # Wait 5 seconds
    time.sleep(5)