# ==========================================================
# 🌾 Mango Profit Prediction Backend (Final Fixed Version)
# ==========================================================
from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import datetime
import os

# ----------------------------------------------------------
# 1️⃣ Setup Flask
# ----------------------------------------------------------
app = Flask(__name__)
CORS(app)

# ----------------------------------------------------------
# 2️⃣ Load Trained Model
# ----------------------------------------------------------
model = xgb.XGBRegressor()
model.load_model("xgb_model_v3.json")  # Must match your trained model filename

# ----------------------------------------------------------
# 3️⃣ Dummy Weather Fetcher
# ----------------------------------------------------------
def fetch_weather_data(induction_date, harvest_date, latitude=15.3491, longitude=119.9668):
    induction_dt = pd.to_datetime(induction_date)
    harvest_dt = pd.to_datetime(harvest_date)
    dates = pd.date_range(start=induction_dt, end=harvest_dt)

    df = pd.DataFrame({
        "date": dates,
        "max_temp": 32 + np.random.randn(len(dates)),
        "min_temp": 24 + np.random.randn(len(dates)),
        "rainfall(mm)": 5 + np.random.randn(len(dates)),
        "source": "forecast" if harvest_dt > pd.Timestamp.now() else "historical"
    })
    return df

# ----------------------------------------------------------
# 4️⃣ Compute Weather Summary
# ----------------------------------------------------------
def compute_weather_summary(induction_start, harvest_date, weather_df):
    try:
        induction_dt = pd.to_datetime(induction_start)
        harvest_dt = pd.to_datetime(harvest_date)
    except Exception:
        return {"avg_temp": 0.0, "avg_rainfall": 0.0, "total_rainfall": 0.0}

    if weather_df is None or weather_df.empty:
        return {"avg_temp": 0.0, "avg_rainfall": 0.0, "total_rainfall": 0.0}

    mask = (weather_df["date"] >= induction_dt) & (weather_df["date"] <= harvest_dt)
    stage_weather = weather_df.loc[mask]

    if stage_weather.empty:
        return {"avg_temp": 0.0, "avg_rainfall": 0.0, "total_rainfall": 0.0}

    avg_temp = ((stage_weather["max_temp"] + stage_weather["min_temp"]) / 2).mean()
    avg_rainfall = stage_weather["rainfall(mm)"].mean()
    total_rainfall = stage_weather["rainfall(mm)"].sum()

    return {
        "avg_temp": float(avg_temp),
        "avg_rainfall": float(avg_rainfall),
        "total_rainfall": float(total_rainfall)
    }

# ----------------------------------------------------------
# 5️⃣ Feature Order (exactly like model training)
# ----------------------------------------------------------
BASE_FEATURES = [
    "induced_trees", "spraying_frequency", "labor_worker", "working_days",
    "labor_cost", "revenue", "growing_days", "total_yield",
    "avg_temp", "avg_rainfall", "total_rainfall",
    "fertilizer_No", "fertilizer_Yes",
    "process_Chemical Induction", "process_Natural", "process_Palusot"
]

# ----------------------------------------------------------
# 6️⃣ Preprocess Input
# ----------------------------------------------------------
def preprocess_input(data, weather_df):
    def to_float_safe(x):
        try:
            return float(x)
        except:
            return 0.0

    induced_trees = to_float_safe(data.get("treesInduced", 0))
    spraying_frequency = to_float_safe(data.get("sprayingFrequency", 0))
    labor_worker = to_float_safe(data.get("workers", 0))
    working_days = to_float_safe(data.get("workingDays", 0))
    revenue = to_float_safe(data.get("revenue", 0))
    total_yield = to_float_safe(data.get("totalYield", 0))
    labor_cost = labor_worker * working_days * 500

    induction_start = data.get("inductionStart", "2024-01-01")
    harvest_date = data.get("harvestDate", "2024-05-01")
    induction_dt = pd.to_datetime(induction_start)
    harvest_dt = pd.to_datetime(harvest_date)
    growing_days = max(0, (harvest_dt - induction_dt).days)

    fertilizer_usage = str(data.get("fertilizerUsage", "No")).strip().lower()
    fert_yes = 1.0 if fertilizer_usage in ("yes", "y", "true", "1") else 0.0
    fert_no = 1.0 - fert_yes

    process_raw = str(data.get("productionProcess", "Chemical Induction")).strip().lower()
    proc_chemical = 1.0 if process_raw == "chemical induction" else 0.0
    proc_natural = 1.0 if process_raw == "natural" else 0.0
    proc_palusot = 1.0 if process_raw == "palusot" else 0.0

    weather_summary = compute_weather_summary(induction_dt, harvest_dt, weather_df)
    avg_temp = weather_summary["avg_temp"]
    avg_rainfall = weather_summary["avg_rainfall"]
    total_rainfall = weather_summary["total_rainfall"]

    X_input = pd.DataFrame([{
        "induced_trees": induced_trees,
        "spraying_frequency": spraying_frequency,
        "labor_worker": labor_worker,
        "working_days": working_days,
        "labor_cost": labor_cost,
        "revenue": revenue,
        "growing_days": growing_days,
        "total_yield": total_yield,
        "avg_temp": avg_temp,
        "avg_rainfall": avg_rainfall,
        "total_rainfall": total_rainfall,
        "fertilizer_No": fert_no,
        "fertilizer_Yes": fert_yes,
        "process_Chemical Induction": proc_chemical,
        "process_Natural": proc_natural,
        "process_Palusot": proc_palusot
    }])

    # Reindex and force rename to guarantee correct name
    X_input = X_input.reindex(columns=BASE_FEATURES)
    X_input.rename(columns={"process_Chemical_Induction": "process_Chemical Induction"}, inplace=True)
    X_input = X_input.astype(float)

    print("✅ Final Columns:", list(X_input.columns))  # Debug check
    return X_input

# ----------------------------------------------------------
# 7️⃣ Routes
# ----------------------------------------------------------
@app.route("/")
def home():
    return "✅ Mango Profit Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data received"}), 400

        induction_start = data.get("inductionStart", "2024-01-01")
        harvest_date = data.get("harvestDate", "2024-05-01")
        weather_df = fetch_weather_data(induction_start, harvest_date)

        X_input = preprocess_input(data, weather_df)

        # Force rename once more before prediction (absolute guarantee)
        X_input.rename(columns={"process_Chemical_Induction": "process_Chemical Induction"}, inplace=True)
        print("🚀 Columns sent to model:", list(X_input.columns))

        prediction = model.predict(X_input)
        net_profit = float(prediction[0])

        period_start = weather_df["date"].min().strftime("%Y-%m-%d") if not weather_df.empty else None
        period_end = weather_df["date"].max().strftime("%Y-%m-%d") if not weather_df.empty else None
        source = weather_df["source"].iloc[0] if "source" in weather_df else "unknown"

        return jsonify({
            "net_profit": net_profit,
            "features": {k: float(v) for k, v in X_input.iloc[0].to_dict().items()},
            "weather": {
                "avg_temp": float(X_input["avg_temp"].iloc[0]),
                "avg_rainfall": float(X_input["avg_rainfall"].iloc[0]),
                "total_rainfall": float(X_input["total_rainfall"].iloc[0]),
                "period_start": period_start,
                "period_end": period_end,
                "source": source
            }
        })

    except Exception as e:
        print("❌ Prediction Error:", str(e))
        return jsonify({"error": str(e)}), 500

# ----------------------------------------------------------
# 8️⃣ Run Server
# ----------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
