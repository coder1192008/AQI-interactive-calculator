from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

app = Flask(__name__)

# CPCB AQI breakpoints
breakpoints = {
    "PM2.5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200), (91, 120, 201, 300), (121, 250, 301, 400), (251, 500, 401, 500)],
    "PM10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200), (251, 350, 201, 300), (351, 430, 301, 400), (431, 1000, 401, 500)],
    "NO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200), (181, 280, 201, 300), (281, 400, 301, 400), (401, 1000, 401, 500)],
    "SO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200), (381, 800, 201, 300), (801, 1600, 301, 400), (1601, 10000, 401, 500)],
    "CO": [(0, 1, 0, 50), (1.1, 2, 51, 100), (2.1, 10, 101, 200), (10.1, 17, 201, 300), (17.1, 34, 301, 400), (34.1, 50, 401, 500)],
    "O3": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200), (169, 208, 201, 300), (209, 748, 301, 400), (749, 1000, 401, 500)]
}

def calculate_individual_aqi(pollutant, concentration):
    for BLo, BHi, ILo, IHi in breakpoints.get(pollutant, []):
        if BLo <= concentration <= BHi:
            return ((IHi - ILo) / (BHi - BLo)) * (concentration - BLo) + ILo
    return None

def calculate_overall_aqi(inputs):
    aqi_values = {}
    for pollutant, value in inputs.items():
        aqi = calculate_individual_aqi(pollutant, value)
        if aqi is not None:
            aqi_values[pollutant] = round(aqi, 2)
    dominant = max(aqi_values, key=aqi_values.get)
    overall = max(aqi_values.values())
    category = (
        "Good" if overall <= 50 else
        "Satisfactory" if overall <= 100 else
        "Moderate" if overall <= 200 else
        "Poor" if overall <= 300 else
        "Very Poor" if overall <= 400 else
        "Severe"
    )
    health_risks = {
        "Good": "Minimal impact.",
        "Satisfactory": "Minor breathing discomfort to sensitive people.",
        "Moderate": "Breathing discomfort to heart patients.",
        "Poor": "Respiratory illness on prolonged exposure.",
        "Very Poor": "Effect on healthy people and serious impact on sick.",
        "Severe": "Emergency conditions. Serious health impacts."
    }
    tips = {
        "PM2.5": "Use air purifiers, avoid outdoor activities.",
        "PM10": "Sprinkle water on roads, avoid construction dust.",
        "NO2": "Reduce vehicle usage, promote public transport.",
        "SO2": "Avoid burning fuels, use cleaner alternatives.",
        "CO": "Ensure proper ventilation, avoid enclosed vehicle idling.",
        "O3": "Limit exposure during afternoon hours."
    }
    return {
        "dominant_pollutant": dominant,
        "overall_aqi": round(overall, 2),
        "category": category,
        "health_message": health_risks[category],
        "improvement_tip": tips.get(dominant, "General pollution control measures."),
        "individual_aqi": aqi_values
    }

# Load and train ML model using only CSV data
df = pd.read_csv("city_day.csv")
features = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
df = df.dropna(subset=features + ["AQI"])
X = df[features]
y = df["AQI"]

# Train-test split and model training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
r2 = round(r2_score(y_test, y_pred), 3)
mae = round(mean_absolute_error(y_test, y_pred), 2)

@app.route("/", methods=["GET", "POST"])
def index():
    data = None
    if request.method == "POST":
        try:
            inputs = {}
            for pollutant in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]:
                value = request.form.get(pollutant, "").strip()
                if not value.replace('.', '', 1).isdigit():
                    raise ValueError(f"{pollutant} must be a number.")
                inputs[pollutant] = float(value)

            aqi_data = calculate_overall_aqi(inputs)
            predicted = model.predict([list(inputs.values())])[0]
            aqi_data["ml_predicted_aqi"] = min(round(predicted, 2), 500)
            aqi_data["r2_score"] = r2
            aqi_data["mae_score"] = mae
            data = aqi_data
        except ValueError as e:
            data = {"error": f"Invalid input! {str(e)}"}
    return render_template("index.html", data=data)

if __name__ == "__main__":
    app.run(debug=True)