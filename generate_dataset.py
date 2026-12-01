import pandas as pd
import numpy as np
import os

# =========================================================
# SETTINGS
# =========================================================

np.random.seed(42)

n = 6000


# =========================================================
# GENERATE SENSOR VALUES
# =========================================================

pH = np.random.uniform(5.0, 9.0, n)

TDS = np.random.uniform(100, 1200, n)

Turbidity = np.random.uniform(0.5, 20.0, n)

Temperature = np.random.uniform(20, 35, n)


# =========================================================
# CALCULATE WATER QUALITY SCORE
# =========================================================

score = np.zeros(n)


# -------------------------
# pH contribution
# -------------------------

ph_score = np.where(
    (pH >= 6.5) & (pH <= 8.5),
    30,
    10
)

score += ph_score


# -------------------------
# TDS contribution
# -------------------------

tds_score = np.where(
    TDS <= 500,
    30,
    np.where(
        TDS <= 800,
        20,
        8
    )
)

score += tds_score


# -------------------------
# Turbidity contribution
# -------------------------

turbidity_score = np.where(
    Turbidity <= 5,
    25,
    np.where(
        Turbidity <= 10,
        15,
        5
    )
)

score += turbidity_score


# -------------------------
# Temperature contribution
# -------------------------

temperature_score = np.where(
    (Temperature >= 20) & (Temperature <= 30),
    15,
    8
)

score += temperature_score


# =========================================================
# ADD SMALL RANDOM NOISE
# =========================================================

score += np.random.normal(
    0,
    8,
    n
)


# =========================================================
# CREATE QUALITY LABEL
# =========================================================

quality = np.where(
    score >= 70,
    "Good",
    np.where(
        score >= 45,
        "Moderate",
        "Poor"
    )
)


# =========================================================
# CREATE DATAFRAME
# =========================================================

data = pd.DataFrame({

    "pH": pH,

    "TDS": TDS,

    "Turbidity": Turbidity,

    "Temperature": Temperature,

    "Quality": quality
})


# =========================================================
# ROUND VALUES
# =========================================================

data["pH"] = data["pH"].round(2)

data["TDS"] = data["TDS"].round(2)

data["Turbidity"] = data["Turbidity"].round(2)

data["Temperature"] = data["Temperature"].round(2)


# =========================================================
# SHUFFLE
# =========================================================

data = data.sample(
    frac=1,
    random_state=42
).reset_index(
    drop=True
)


# =========================================================
# CREATE DATASET FOLDER
# =========================================================

os.makedirs(
    "dataset",
    exist_ok=True
)


# =========================================================
# SAVE DATASET
# =========================================================

file_path = "dataset/water_quality.csv"

data.to_csv(
    file_path,
    index=False
)


# =========================================================
# DISPLAY INFORMATION
# =========================================================

print()
print("=" * 60)

print("SMART WATER QUALITY DATASET")

print("=" * 60)

print()

print(f"Total records: {len(data)}")

print()

print("Water Quality Distribution:")

print(
    data["Quality"].value_counts()
)

print()

print("Dataset saved successfully!")

print(
    f"Location: {file_path}"
)

print()

print("First 10 records:")

print(
    data.head(10)
)