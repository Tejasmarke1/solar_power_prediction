import requests
import pandas as pd
from geopy.geocoders import Nominatim
import time

# Initialize geolocator
geolocator = Nominatim(user_agent="solar_power_prediction")

# List of cities
cities = [
    "Pune", "Mumbai", "Surat", "Ahmedabad", "Nagpur", "Delhi", "Chandigarh", "Jaipur", 
    "Kolkata", "Patna", "Bengaluru", "Chennai", "Kochi", "Ranchi", "Lucknow", "Shimla", 
    "Dharamshala", "Srinagar", "Indore", "Hyderabad", "Visakhapatnam", "Raipur", "Akola", 
    "Jodhpur", "Bikaner", "Jaisalmer", "Leh", "Manali", "Dehradun", "Manipur", "Mizoram", 
    "Guwahati", "Darjeeling", "Jamnagar", "Bhuj", "Kanpur"
]

# Function to get coordinates
def get_lat_lon(city):
    try:
        location = geolocator.geocode(city)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print(f"Geocoding failed for {city}: {e}")
    return None, None

# Function to fetch NASA POWER data
def fetch_nasa_power_data(lat, lon, start_date="20200101", end_date="20241231"):
    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M,WS2M,RH2M,CLRSKY_KT",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start_date,
        "end": end_date,
        "format": "JSON"
    }
    try:
        response = requests.get(base_url, params=params, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if "properties" in data and "parameter" in data["properties"]:
                df = pd.DataFrame(data["properties"]["parameter"])
                df = df.T  # Transpose so dates are rows
                df.reset_index(inplace=True)
                df.rename(columns={"index": "Date"}, inplace=True)
                return df
    except Exception as e:
        print(f"Error fetching NASA POWER data: {e}")
    return None

# Main loop to fetch and merge all cities' data
all_data = []
for city in cities:
    print(f"Fetching data for {city}...")
    lat, lon = get_lat_lon(city)
    if lat is None or lon is None:
        print(f"⚠ Skipping {city} due to missing coordinates.")
        continue

    df = fetch_nasa_power_data(lat, lon)
    if df is not None:
        df["City"] = city
        all_data.append(df)
    else:
        print(f"Failed to fetch NASA POWER data for {city}")
    
    time.sleep(1)  # Be nice to the API

# Merge all into one DataFrame
if all_data:
    merged_df = pd.concat(all_data, ignore_index=True)
    merged_df.to_csv("solar_dataset.csv", index=False)
    print("All city data merged into 'solar_dataset.csv'")
else:
    print("No data collected.")
