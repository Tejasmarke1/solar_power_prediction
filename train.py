# train.py
import datetime
import joblib
import os
import argparse
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb

from utils import geocode_city, fetch_nasa_power_daily, json_to_df, build_features, train_test_split_time

def train_pipeline(city, start_date, end_date, out_dir="models"):
    lat, lon = geocode_city(city)
    print(f"Geocoded {city} -> {lat}, {lon}")

    params = "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,CLOUD_AMT_DAY"
    json_data = fetch_nasa_power_daily(lat, lon, start_date, end_date, parameters=params)
    param_list = params.split(",")
    df_raw = json_to_df(json_data, param_list)

    df = build_features(df_raw)
    # choose features
    feature_cols = [
        "G_W_m2_avg", "T_ambient_C", "T_cell_C",
        "G_lag_1","G_lag_2","G_lag_3","G_lag_7",
        "P_lag_1","P_lag_7",
        "G_roll7_mean","P_roll7_mean",
        "sin_doy","cos_doy","month","weekday"
    ]
    # include weather if available
    for col in ["wind_speed","rh","cloud"]:
        if col in df.columns:
            feature_cols.append(col)

    # filter only columns that exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].values
    y = df["P_per_m2_W"].values

    train_df, test_df = train_test_split_time(df, test_days=90)
    X_train = train_df[feature_cols].values
    y_train = train_df["P_per_m2_W"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["P_per_m2_W"].values

    # scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # XGBoost regressor (baseline)
    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="auto"
    )
    model.fit(X_train_scaled, y_train,
              eval_set=[(X_train_scaled, y_train), (X_test_scaled, y_test)],
              early_stopping_rounds=25, verbose=50)

    preds = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print(f"Test MAE: {mae:.3f}, RMSE: {rmse:.3f}")

    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "xgb_model.joblib")
    scaler_path = os.path.join(out_dir, "scaler.joblib")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Saved model to {model_path} and scaler to {scaler_path}")

    # Save a sample processed dataset for inspection
    df.to_csv(os.path.join(out_dir, f"processed_{city.replace(' ','_')}.csv"), index=False)
    return model_path, scaler_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--city", type=str, required=True, help="City name")
    parser.add_argument("--start", type=str, default="20220101", help="YYYYMMDD")
    parser.add_argument("--end", type=str, default=None, help="YYYYMMDD")
    args = parser.parse_args()

    start = datetime.datetime.strptime(args.start, "%Y%m%d").date()
    end = datetime.date.today() if args.end is None else datetime.datetime.strptime(args.end, "%Y%m%d").date()

    train_pipeline(args.city, start, end)
