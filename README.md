# 💧 Smart Water Quality Prediction

An AI-powered water quality monitoring and prediction system built using Python, Machine Learning, Streamlit, and IoT sensor data.

## 📌 Project Overview

The Smart Water Quality Prediction system aims to monitor water quality parameters and predict water quality using machine learning techniques.

The application provides an interactive dashboard to explore water quality data, simulate sensor readings, and display prediction results.

## ✨ Key Features

- **Water Quality Prediction:** Uses a trained machine learning model to predict water quality.
- **Interactive Dashboard:** Streamlit-based user interface.
- **Sensor Data Simulation:** Simulates live water quality sensor readings.
- **Dataset Management:** Supports water quality and live sensor datasets.
- **Model Training:** Includes scripts for training the prediction model.
- **IoT Integration:** Includes a ThingSpeak integration module.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Streamlit
- Pandas
- NumPy
- Plotly
- Joblib
- IoT / ThingSpeak

## 📂 Project Structure

```text
Smart-Water-Quality/
│
├── app.py
├── dataset/
│   ├── live_sensor_data.csv
│   └── water_quality.csv
│
├── data/
├── model/
├── generate_dataset.py
├── simulator.py
├── thingspeak_ai.py
├── train_model.py
├── water_quality_model.pkl
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Smart-Water-Quality
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 🔍 How It Works

1. Water quality data is collected from the available dataset or simulated sensor readings.
2. The data is processed using Python libraries.
3. A machine learning model is trained using the training script.
4. The trained model is used for water quality prediction.
5. Results are presented through an interactive Streamlit dashboard.

## 🎯 Project Objective

To develop an intelligent water quality monitoring and prediction solution using machine learning and IoT-based data sources, helping users analyze water quality information through an interactive dashboard.

## 👩‍💻 Developer

Developed as a Python, Machine Learning, and IoT project.

