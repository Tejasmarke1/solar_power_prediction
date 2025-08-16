# app.py
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import joblib
import datetime
from utils import geocode_city, fetch_nasa_power_daily, json_to_df, build_features
import os
import numpy as np
import pandas as pd

MODEL_PATH = "models/xgb_model.joblib"
SCALER_PATH = "models/scaler.joblib"

app = FastAPI(title="Solar Predictor API")

# load model
if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
else:
    model = None
    scaler = None

class PredictRequest(BaseModel):
    city: str
    date: str = None  # optional YYYY-MM-DD; if None => use most recent available date in NASA POWER

@app.get("/")
def root():
    return {"status":"ok","message":"Solar Predictor API"}

@app.post("/predict")
def predict(req: PredictRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not available. Train first.")

    try:
        lat, lon = geocode_city(req.city)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Geocoding failed: {e}")

    # For prediction we need historical context (lags). We'll fetch a window ending at target date.
    if req.date:
        target = datetime.datetime.strptime(req.date, "%Y-%m-%d").date()
    else:
        target = datetime.date.today() - datetime.timedelta(days=1)  # yesterday as safe default

    window_start = target - datetime.timedelta(days=30)
    try:
        params = "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,CLOUD_AMT_DAY"
        raw_json = fetch_nasa_power_daily(lat, lon, window_start, target, parameters=params)
        df_raw = json_to_df(raw_json, params.split(","))
        df_features = build_features(df_raw)
        # pick last record (target day)
        row = df_features[df_features["date"]==pd.to_datetime(target)]
        if row.empty:
            raise HTTPException(status_code=400, detail="Target date not present in fetched data.")
        # select the same features used during training
        feature_cols = [c for c in [
            "G_W_m2_avg", "T_ambient_C", "T_cell_C",
            "G_lag_1","G_lag_2","G_lag_3","G_lag_7",
            "P_lag_1","P_lag_7",
            "G_roll7_mean","P_roll7_mean",
            "sin_doy","cos_doy","month","weekday",
            "wind_speed","rh","cloud"
        ] if c in row.columns]
        X = row[feature_cols].values
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        # Also return irradiance and a rough energy/day (Wh/m^2/day)
        G_kwh = row["G_kWh_m2_day"].values[0]
        energy_wh_m2 = G_kwh * 1000.0  # Wh/m^2/day
        result = {
            "city": req.city,
            "date": target.isoformat(),
            "pred_P_per_m2_W": float(pred),
            "G_kWh_m2_day": float(G_kwh),
            "energy_Wh_m2_day": float(energy_wh_m2)
        }
        return result
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

