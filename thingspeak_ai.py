import requests
import pandas as pd
import joblib
import os
from datetime import datetime


# ============================================================
# THINGSPEAK SETTINGS
# ============================================================

CHANNEL_ID = "3527763"

# Put your ThingSpeak READ API KEY here
READ_API_KEY = "F8FYTO7EOVM5T71C"


THINGSPEAK_URL = (
    f"https://api.thingspeak.com/channels/"
    f"{CHANNEL_ID}/feeds.json"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

MODEL_PATH = "water_quality_model.pkl"

CSV_PATH = "dataset/live_sensor_data.csv"


FEATURES = [
    "pH",
    "TDS",
    "Turbidity",
    "Temperature"
]


# ============================================================
# LOAD AI MODEL
# ============================================================

print()
print("==============================================")
print(" SMART WATER QUALITY - THINGSPEAK + AI")
print("==============================================")
print()

print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

print("AI model loaded successfully!")
print()


# ============================================================
# GET LATEST DATA FROM THINGSPEAK
# ============================================================

def get_latest_sensor_data():

    params = {
        "api_key": READ_API_KEY,
        "results": 1
    }

    response = requests.get(
        THINGSPEAK_URL,
        params=params,
        timeout=10
    )

    if response.status_code != 200:

        print(
            "ThingSpeak connection failed."
        )

        print(
            "HTTP Status:",
            response.status_code
        )

        return None


    data = response.json()

    feeds = data.get("feeds", [])


    if not feeds:

        print("No sensor data found in ThingSpeak.")

        return None


    latest = feeds[-1]


    # --------------------------------------------------------
    # Convert ThingSpeak values
    # --------------------------------------------------------

    ph = float(latest["field1"])

    tds = float(latest["field2"])

    turbidity = float(latest["field3"])

    temperature = float(latest["field4"])


    timestamp = latest.get(
        "created_at",
        datetime.now().isoformat()
    )


    return {
        "Timestamp": timestamp,
        "pH": ph,
        "TDS": tds,
        "Turbidity": turbidity,
        "Temperature": temperature
    }


# ============================================================
# GET SENSOR DATA
# ============================================================

sensor_data = get_latest_sensor_data()


if sensor_data is None:

    print()
    print("Unable to get sensor data.")
    print("Check your ThingSpeak Read API Key.")
    print()

    exit()


# ============================================================
# DISPLAY SENSOR DATA
# ============================================================

print("----------------------------------------------")
print("LATEST IoT SENSOR DATA")
print("----------------------------------------------")

print(
    f"pH            : {sensor_data['pH']:.2f}"
)

print(
    f"TDS           : {sensor_data['TDS']:.2f} ppm"
)

print(
    f"Turbidity     : {sensor_data['Turbidity']:.2f} NTU"
)

print(
    f"Temperature   : {sensor_data['Temperature']:.2f} °C"
)

print("----------------------------------------------")


# ============================================================
# PREPARE DATA FOR AI
# ============================================================

input_data = pd.DataFrame(
    [[
        sensor_data["pH"],
        sensor_data["TDS"],
        sensor_data["Turbidity"],
        sensor_data["Temperature"]
    ]],
    columns=FEATURES
)


# ============================================================
# AI PREDICTION
# ============================================================

prediction = model.predict(input_data)[0]


# ============================================================
# AI CONFIDENCE
# ============================================================

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(
        input_data
    )[0]

    confidence = max(probabilities) * 100

else:

    confidence = 0


# ============================================================
# DISPLAY AI RESULT
# ============================================================

print()
print("----------------------------------------------")
print("AI WATER QUALITY PREDICTION")
print("----------------------------------------------")

print(
    "Water Quality :",
    prediction
)

print(
    f"AI Confidence : {confidence:.2f}%"
)

print("----------------------------------------------")


# ============================================================
# SAVE TO LIVE CSV
# ============================================================

sensor_data["Quality"] = prediction

sensor_data["Confidence"] = confidence


new_data = pd.DataFrame(
    [sensor_data]
)


# Create dataset folder if necessary

os.makedirs(
    "dataset",
    exist_ok=True
)


# Append to CSV

if os.path.exists(CSV_PATH):

    new_data.to_csv(
        CSV_PATH,
        mode="a",
        header=False,
        index=False
    )

else:

    new_data.to_csv(
        CSV_PATH,
        index=False
    )


print()
print("AI result saved to:")

print(CSV_PATH)

print()
print("==============================================")
print(" PROCESS COMPLETED")
print("==============================================")