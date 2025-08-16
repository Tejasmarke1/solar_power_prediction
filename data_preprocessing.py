import pandas as pd

# Load dataset
df = pd.read_csv("data/solar_dataset.csv")

# Rename first column from "Date" to "PARAMETER"
df = df.rename(columns={df.columns[0]: "PARAMETER"})

# Melt: turn all date columns into rows
df_melted = df.melt(
    id_vars=["PARAMETER", "City"], 
    var_name="Date", 
    value_name="Value"
)

# Pivot: make each PARAMETER a column
df_tidy = df_melted.pivot_table(
    index=["City", "Date"], 
    columns="PARAMETER", 
    values="Value"
).reset_index()

# Clean column names
df_tidy.columns.name = None  

# Convert Date from string to datetime
df_tidy["Date"] = pd.to_datetime(df_tidy["Date"], format="%Y%m%d")

# Add solar power output (kWh/m²/day * efficiency)
efficiency = 0.18  # 18% panel efficiency
df_tidy["Solar_Power_Output"] = df_tidy["ALLSKY_SFC_SW_DWN"] * efficiency

# Save clean dataset
df_tidy.to_csv("data/solar_dataset_tidy.csv", index=False)

print(df_tidy.head())
