import pandas as pd
import numpy as np

# -------------------------
# 1. Ensure Date is datetime

df=pd.read_csv("data/solar_dataset_tidy.csv")
# -------------------------
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# -------------------------
# 2. Time-based features
# -------------------------
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["DayOfWeek"] = df["Date"].dt.dayofweek   # Monday=0, Sunday=6
df["DayOfYear"] = df["Date"].dt.dayofyear
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)

# -------------------------
# 3. Rolling / Lag Features
# -------------------------
# Lag features (previous day values)
df["Lag1_Output"] = df["Solar_Power_Output"].shift(1)
df["Lag7_Output"] = df["Solar_Power_Output"].shift(7)

# Rolling averages (trend capture)
df["Rolling3_Output"] = df["Solar_Power_Output"].shift(1).rolling(window=3).mean()
df["Rolling7_Output"] = df["Solar_Power_Output"].shift(1).rolling(window=7).mean()

# -------------------------
# 4. Interaction features
# -------------------------
df["Temp_Humidity_Index"] = df["T2M"] * df["RH2M"] / 100
df["Solar_ClearRatio"] = df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_KT"] + 1e-5)

# -------------------------
# 5. Aggregations per City (optional)
# -------------------------
city_means = df.groupby("City")[["Solar_Power_Output","T2M","RH2M"]].transform("mean")
df["City_Avg_Output"] = city_means["Solar_Power_Output"]
df["City_Avg_Temp"]   = city_means["T2M"]
df["City_Avg_Humidity"] = city_means["RH2M"]

# -------------------------
# 6. Drop NaN caused by shift/rolling
# -------------------------
df = df.dropna().reset_index(drop=True)

print(df.head(10))


df.to_csv("data/solar_dataset_tidy_with_features.csv", index=False)
