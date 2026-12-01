import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# LOAD DATASET
# =========================================================

file_path = "dataset/water_quality.csv"

data = pd.read_csv(file_path)


print()
print("=" * 60)
print("SMART WATER QUALITY AI MODEL")
print("=" * 60)

print()

print("Dataset loaded successfully!")

print(
    f"Total records: {len(data)}"
)

print()

print("Class Distribution:")

print(
    data["Quality"].value_counts()
)

print()


# =========================================================
# FEATURES
# =========================================================

features = [
    "pH",
    "TDS",
    "Turbidity",
    "Temperature"
]


X = data[features]

y = data["Quality"]


# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print(
    f"Training records: {len(X_train)}"
)

print(
    f"Testing records: {len(X_test)}"
)

print()


# =========================================================
# RANDOM FOREST MODEL
# =========================================================

print("Training Random Forest...")

print()


model = RandomForestClassifier(

    n_estimators=120,

    max_depth=8,

    min_samples_split=8,

    min_samples_leaf=4,

    max_features="sqrt",

    random_state=42,

    n_jobs=-1
)


# =========================================================
# TRAIN MODEL
# =========================================================

model.fit(
    X_train,
    y_train
)


print("Training completed!")

print()


# =========================================================
# TEST MODEL
# =========================================================

y_pred = model.predict(
    X_test
)


# =========================================================
# ACCURACY
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("=" * 60)

print(
    f"MODEL ACCURACY: {accuracy * 100:.2f}%"
)

print("=" * 60)

print()


# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("CLASSIFICATION REPORT")

print()

print(
    classification_report(
        y_test,
        y_pred
    )
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

print("CONFUSION MATRIX")

print()

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)

print()


# =========================================================
# FEATURE IMPORTANCE
# =========================================================

print("FEATURE IMPORTANCE")

print()

importance = pd.DataFrame({

    "Feature": features,

    "Importance": model.feature_importances_

})


importance = importance.sort_values(
    "Importance",
    ascending=False
)


print(importance)

print()


# =========================================================
# SAVE MODEL
# =========================================================

model_path = "water_quality_model.pkl"

joblib.dump(
    model,
    model_path
)


print("=" * 60)

print("MODEL SAVED SUCCESSFULLY!")

print("=" * 60)

print()

print(
    f"Saved to: {model_path}"
)

print()


# =========================================================
# TEST SAMPLE 1
# =========================================================

print("TEST SAMPLE 1")

sample_good = pd.DataFrame({

    "pH": [7.2],

    "TDS": [300],

    "Turbidity": [2],

    "Temperature": [25]

})


prediction = model.predict(
    sample_good
)[0]


probability = model.predict_proba(
    sample_good
)[0]


confidence = max(
    probability
) * 100


print(
    f"Prediction: {prediction}"
)

print(
    f"Confidence: {confidence:.2f}%"
)

print()


# =========================================================
# TEST SAMPLE 2
# =========================================================

print("TEST SAMPLE 2")

sample_poor = pd.DataFrame({

    "pH": [5.5],

    "TDS": [1000],

    "Turbidity": [15],

    "Temperature": [32]

})


prediction = model.predict(
    sample_poor
)[0]


probability = model.predict_proba(
    sample_poor
)[0]


confidence = max(
    probability
) * 100


print(
    f"Prediction: {prediction}"
)

print(
    f"Confidence: {confidence:.2f}%"
)

print()

print("=" * 60)
print("TRAINING FINISHED")
print("=" * 60)