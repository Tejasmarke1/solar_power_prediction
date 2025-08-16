import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt


df = pd.read_csv("data/solar_dataset_tidy_with_features.csv")

# -------------------------
# 1. Handle Missing Values
# -------------------------
# Forward fill + backward fill for time series gaps


df = df.fillna(method="ffill").fillna(method="bfill")

# -------------------------
# 2. Features & Target
# -------------------------
features = [
    "ALLSKY_SFC_SW_DWN","CLRSKY_KT","RH2M","T2M","WS2M",
    "Year","Month","Day","DayOfWeek","DayOfYear","WeekOfYear","Is_Weekend",
    "Lag1_Output","Lag7_Output","Rolling3_Output","Rolling7_Output",
    "Temp_Humidity_Index","Solar_ClearRatio",
    "City_Avg_Output","City_Avg_Temp","City_Avg_Humidity"
]
target = "Solar_Power_Output"

X = df[features]
y = df[target]

# -------------------------
# 3. Scaling (StandardScaler or MinMaxScaler)
# -------------------------
scaler = StandardScaler()   # Or MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# 4. Train/Test Split (time-aware)
# -------------------------
# 80% train, 20% test without shuffling (to preserve time order)
split_idx = int(len(df) * 0.8)
X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# -------------------------
# 5. XGBoost Model Training
# -------------------------
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

model.fit(X_train, y_train, 
          eval_set=[(X_test, y_test)],  
          
          verbose=False)

# -------------------------
# 6. Evaluation
# -------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")

# -------------------------
# 7. Plot Predictions vs Actual
# -------------------------
plt.figure(figsize=(12,6))
plt.plot(y_test.values, label="Actual", alpha=0.8)
plt.plot(y_pred, label="Predicted", alpha=0.8)
plt.title("XGBoost Solar Power Forecasting")
plt.xlabel("Time (test set index)")
plt.ylabel("Solar Power Output")
plt.legend()
plt.show()

# -------------------------
# 8. Feature Importance
# -------------------------
importances = model.feature_importances_
feat_imp = pd.DataFrame({"Feature": features, "Importance": importances})
feat_imp = feat_imp.sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10,6))
plt.barh(feat_imp["Feature"], feat_imp["Importance"])
plt.title("Feature Importance - XGBoost")
plt.gca().invert_yaxis()
plt.show()
