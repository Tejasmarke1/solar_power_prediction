from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import requests
import joblib
from datetime import datetime, timedelta
import os
import logging
from typing import Optional, Dict, Any, List
import asyncio
import aiohttp
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------
# Global variables and startup
# -------------------------------
model = None
FEATURES = [
    "ALLSKY_SFC_SW_DWN","CLRSKY_KT","RH2M","T2M","WS2M",
    "Year","Month","Day","DayOfWeek","DayOfYear","WeekOfYear","Is_Weekend",
    "Lag1_Output","Lag7_Output","Rolling3_Output","Rolling7_Output",
    "Temp_Humidity_Index","Solar_ClearRatio",
    "City_Avg_Output","City_Avg_Temp","City_Avg_Humidity"
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global model
    try:
        model = joblib.load("models/xgboost_model.pkl")
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise HTTPException(status_code=500, detail="Failed to load prediction model")
    
    yield
    
    # Shutdown
    logger.info("Application shutting down")

app = FastAPI(
    title="Solar Power Prediction API",
    description="API for predicting solar power output with weather data fallbacks",
    version="1.0.0",
    lifespan=lifespan
)

# -------------------------------
# Input schemas
# -------------------------------
class PredictRequest(BaseModel):
    latitude: float = Field(..., ge=-90, le=90, description="Latitude (-90 to 90)")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude (-180 to 180)")
    city: str = Field(default="Unknown", description="City name")
    solar_noct: float = Field(..., gt=0, description="Solar panel NOCT rating")

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    fallback_used: Optional[bool] = None

class PredictionResponse(BaseModel):
    latitude: float
    longitude: float
    city: str
    date: str
    predicted_solar_output: float
    confidence: str
    data_source: str

# -------------------------------
# Helper functions
# -------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features to DataFrame"""
    try:
        df = df.copy()
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        df["DayOfWeek"] = df["Date"].dt.dayofweek
        df["DayOfYear"] = df["Date"].dt.dayofyear
        df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
        df["Is_Weekend"] = (df["DayOfWeek"] >= 5).astype(int)

        # Historical-based features (use forward fill for missing values)
        df["Lag1_Output"] = df["Solar_Power_Output"].shift(1).fillna(df["Solar_Power_Output"].mean())
        df["Lag7_Output"] = df["Solar_Power_Output"].shift(7).fillna(df["Solar_Power_Output"].mean())
        df["Rolling3_Output"] = df["Solar_Power_Output"].shift(1).rolling(3, min_periods=1).mean()
        df["Rolling7_Output"] = df["Solar_Power_Output"].shift(1).rolling(7, min_periods=1).mean()

        # Derived features with safe divisions
        df["Temp_Humidity_Index"] = df["T2M"] * df["RH2M"] / 100
        df["Solar_ClearRatio"] = df["ALLSKY_SFC_SW_DWN"] / (df["CLRSKY_KT"] + 1e-5)

        # City-level aggregates
        df["City_Avg_Output"] = df["Solar_Power_Output"].mean()
        df["City_Avg_Temp"] = df["T2M"].mean()
        df["City_Avg_Humidity"] = df["RH2M"].mean()

        return df
    except Exception as e:
        logger.error(f"Error in add_features: {e}")
        raise ValueError(f"Feature engineering failed: {e}")

def ensure_feature_shape(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure df has all required features, fill missing with reasonable defaults"""
    df = df.copy()
    for col in FEATURES:
        if col not in df.columns:
            # Set reasonable defaults based on feature type
            if "Temp" in col or "T2M" in col:
                df[col] = 25.0  # Default temperature
            elif "Humidity" in col or "RH2M" in col:
                df[col] = 60.0  # Default humidity
            elif "Solar" in col or "ALLSKY" in col:
                df[col] = 5.0   # Default solar radiation
            else:
                df[col] = 0.0
    
    return df[FEATURES].fillna(0.0)

def generate_fallback_data(lat: float, lon: float, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    """Generate synthetic weather data with seasonal + latitude adjustments"""
    try:
        dates = pd.date_range(start=start_date, end=end_date, freq="D")

        # Seasonal adjustments
        doy = np.array([d.timetuple().tm_yday for d in dates])
        seasonal_factor = np.sin(2 * np.pi * doy / 365.25)

        # Latitude-based scaling
        lat_factor = 1 - abs(lat) / 90  # near equator => higher solar

        df = pd.DataFrame({
            "Date": dates,
            "T2M": 20 + 10 * seasonal_factor + 8 * lat_factor + np.random.normal(0, 2, len(dates)),
            "RH2M": 60 + 15 * np.cos(2 * np.pi * doy / 365.25) + np.random.normal(0, 5, len(dates)),
            "WS2M": 2 + 2 * np.random.rand(len(dates)),
            "ALLSKY_SFC_SW_DWN": np.maximum(0, 4 + 5 * seasonal_factor + 3 * lat_factor + np.random.normal(0, 1, len(dates))),
            "CLRSKY_KT": 0.6 + 0.2 * np.sin(2 * np.pi * doy / 365.25) + np.random.normal(0, 0.05, len(dates))
        })

        # Bound corrections
        df["T2M"] = np.clip(df["T2M"], -10, 45)               # realistic temperature
        df["RH2M"] = np.clip(df["RH2M"], 10, 95)              # humidity %
        df["WS2M"] = np.clip(df["WS2M"], 0, 15)               # wind speed m/s
        df["ALLSKY_SFC_SW_DWN"] = np.clip(df["ALLSKY_SFC_SW_DWN"], 0, 12)  # solar radiation kWh/m²/day
        df["CLRSKY_KT"] = np.clip(df["CLRSKY_KT"], 0, 1)      # clearness index

        logger.info(f"Generated fallback data for {len(dates)} days at lat={lat}, lon={lon}")
        return df

    except Exception as e:
        logger.error(f"Error generating fallback data: {e}")
        raise ValueError("Failed to generate fallback weather data")


async def fetch_nasa_daily(lat: float, lon: float, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
    """Fetch NASA POWER data with timeout and error handling"""
    try:
        nasa_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
        params = {
            "parameters": "T2M,RH2M,WS2M,ALLSKY_SFC_SW_DWN,CLRSKY_KT",
            "community": "RE",
            "longitude": lon,
            "latitude": lat,
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON"
        }
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(nasa_url, params=params) as response:
                if response.status != 200:
                    logger.warning(f"NASA API returned status {response.status}")
                    return None
                
                data = await response.json()
                parameter_data = data["properties"]["parameter"]
                
                df = pd.DataFrame({
                    "Date": pd.date_range(start=start_date, end=end_date, freq="D"),
                    "T2M": list(parameter_data["T2M"].values()),
                    "RH2M": list(parameter_data["RH2M"].values()),
                    "WS2M": list(parameter_data["WS2M"].values()),
                    "ALLSKY_SFC_SW_DWN": list(parameter_data["ALLSKY_SFC_SW_DWN"].values()),
                    "CLRSKY_KT": list(parameter_data["CLRSKY_KT"].values())
                })
                
                # Remove any rows with invalid data (-999, NaN, etc.)
                df = df.replace(-999, np.nan).dropna()
                if len(df) == 0:
                    return None
                
                logger.info(f"Successfully fetched NASA data for {len(df)} days")
                return df
                
    except Exception as e:
        logger.warning(f"NASA API failed: {e}")
        return None
    
async def fetch_nasa_hourly(lat: float, lon: float, start_date: datetime, end_date: datetime) -> Optional[pd.DataFrame]:
    """Fetch NASA POWER hourly data and aggregate to daily"""
    try:
        nasa_url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
        params = {
            "parameters": "T2M,RH2M,WS2M,ALLSKY_SFC_SW_DWN,CLRSKY_KT",
            "community": "RE",
            "longitude": lon,
            "latitude": lat,
            "start": start_date.strftime("%Y%m%d"),
            "end": end_date.strftime("%Y%m%d"),
            "format": "JSON"
        }

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get(nasa_url, params=params) as response:
                if response.status != 200:
                    logger.warning(f"NASA Hourly API returned status {response.status}")
                    return None

                data = await response.json()
                parameter_data = data["properties"]["parameter"]

                # Flatten hourly into daily averages
                dates = pd.date_range(start=start_date, end=end_date, freq="H")
                df = pd.DataFrame({
                    "datetime": dates,
                    "T2M": list(parameter_data["T2M"].values()),
                    "RH2M": list(parameter_data["RH2M"].values()),
                    "WS2M": list(parameter_data["WS2M"].values()),
                    "ALLSKY_SFC_SW_DWN": list(parameter_data["ALLSKY_SFC_SW_DWN"].values()),
                    "CLRSKY_KT": list(parameter_data["CLRSKY_KT"].values())
                })
                df["Date"] = df["datetime"].dt.date
                df_daily = df.groupby("Date").mean().reset_index()
                df_daily["Date"] = pd.to_datetime(df_daily["Date"])

                return df_daily

    except Exception as e:
        logger.warning(f"NASA Hourly API failed: {e}")
        return None


async def fetch_openweather(lat: float, lon: float) -> Optional[pd.DataFrame]:
    """Fetch OpenWeatherMap forecast data with error handling"""
    try:
        api_key = os.getenv("OPENWEATHER_API_KEY")
        if not api_key:
            logger.warning("OpenWeather API key not found")
            return None
            
        url = f"https://api.openweathermap.org/data/2.5/forecast"
        params = {
            "lat": lat,
            "lon": lon,
            "appid": api_key,
            "units": "metric"
        }
        
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.get(url, params=params) as response:
                if response.status != 200:
                    logger.warning(f"OpenWeather API returned status {response.status}")
                    return None
                
                data = await response.json()
                
                # Process forecast data
                forecast_data = []
                for item in data["list"]:
                    forecast_data.append({
                        "datetime": pd.to_datetime(item["dt"], unit="s"),
                        "T2M": item["main"]["temp"],
                        "RH2M": item["main"]["humidity"],
                        "WS2M": item["wind"].get("speed", 2.0),
                        "cloud_cover": item["clouds"]["all"]
                    })
                
                df = pd.DataFrame(forecast_data)
                df["Date"] = df["datetime"].dt.date
                
                # Estimate solar radiation from cloud cover (inverse relationship)
                df["ALLSKY_SFC_SW_DWN"] = 8 * (1 - df["cloud_cover"] / 100)
                df["CLRSKY_KT"] = 0.8 * (1 - df["cloud_cover"] / 100) + 0.2
                
                # Aggregate to daily values
                df_daily = df.groupby("Date").agg({
                    "T2M": "mean",
                    "RH2M": "mean", 
                    "WS2M": "mean",
                    "ALLSKY_SFC_SW_DWN": "mean",
                    "CLRSKY_KT": "mean"
                }).reset_index()
                
                df_daily["Date"] = pd.to_datetime(df_daily["Date"])
                logger.info(f"Successfully fetched OpenWeather data for {len(df_daily)} days")
                return df_daily
                
    except Exception as e:
        logger.warning(f"OpenWeather API failed: {e}")
        return None

async def fetch_weather_data(lat: float, lon: float, start_date: datetime, end_date: datetime) -> tuple[pd.DataFrame, str]:
    """Fetch weather data with multiple fallback options"""
    
    logger.info("Attempting NASA Daily...")
    nasa_data = await fetch_nasa_daily(lat, lon, start_date, end_date)
    if nasa_data is not None and len(nasa_data) > 0:
        return nasa_data, "NASA_DAILY"

    logger.info("NASA Daily failed, trying NASA Hourly...")
    nasa_hourly = await fetch_nasa_hourly(lat, lon, start_date, end_date)
    if nasa_hourly is not None and len(nasa_hourly) > 0:
        return nasa_hourly, "NASA_HOURLY"

    logger.info("NASA Hourly failed, trying OpenWeather...")
    owm_data = await fetch_openweather(lat, lon)
    if owm_data is not None and len(owm_data) > 0:
        return owm_data, "OPENWEATHER"

    logger.info("All APIs failed, using synthetic...")
    fallback_data = generate_fallback_data(lat, lon, start_date, end_date)
    return fallback_data, "SYNTHETIC"


# -------------------------------
# Error handlers
# -------------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unexpected error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)}
    )

# -------------------------------
# Health check endpoint
# -------------------------------
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    }

# -------------------------------
# Endpoint 1: Predict today
# -------------------------------
@app.get("/predict", response_model=PredictionResponse)
async def predict_today(
    latitude: float = Query(..., alias="lat", ge=-90, le=90),
    longitude: float = Query(..., alias="lon", ge=-180, le=180), 
    solar_noct: float = Query(..., gt=0),
    city: str = Query(default="Unknown")
):
    """Predict solar power output for today"""
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model not available")
    
    try:
        today = datetime.utcnow().date()
        start_date = today - timedelta(days=30)
        
        # Fetch weather data with fallbacks
        df, data_source = await fetch_weather_data(latitude, longitude, start_date, today)
        
        # Generate placeholder solar output based on solar radiation
        df["Solar_Power_Output"] = np.clip(
            df["ALLSKY_SFC_SW_DWN"] * solar_noct * 0.1 + np.random.normal(0, 0.1, len(df)),
            0, solar_noct
        )
        
        # Add features and prepare for prediction
        df = add_features(df)
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="No valid data available for prediction")
        
        # Use most recent data point
        X = ensure_feature_shape(df.iloc[[-1]])
        prediction = float(model.predict(X)[0])
        
        # Determine confidence based on data source
        confidence_map = {
            "NASA_POWER": "high",
            "OPENWEATHER": "medium", 
            "SYNTHETIC": "low"
        }
        
        return PredictionResponse(
            latitude=latitude,
            longitude=longitude,
            city=city,
            date=str(today),
            predicted_solar_output=round(prediction, 4),
            confidence=confidence_map[data_source],
            data_source=data_source
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# -------------------------------
# Endpoint 2: Forecast next 15 days
# -------------------------------
@app.post("/forecast15")
async def forecast_15_days(req: PredictRequest):
    """Generate 15-day solar power forecast"""
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model not available")
    
    try:
        lat, lon, city, solar_noct = req.latitude, req.longitude, req.city, req.solar_noct
        today = datetime.utcnow().date()
        start_date = today - timedelta(days=30)
        
        # Fetch historical weather data
        df, data_source = await fetch_weather_data(lat, lon, start_date, today)
        
        # Generate historical solar output estimates
        df["Solar_Power_Output"] = np.clip(
            df["ALLSKY_SFC_SW_DWN"] * solar_noct * 0.1 + np.random.normal(0, 0.1, len(df)),
            0, solar_noct
        )
        
        df = add_features(df)
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="No valid historical data for forecasting")
        
        last_known = df.iloc[-1].copy()
        forecast = []
        
        # Generate 15-day forecast
        for i in range(1, 16):
            pred_date = today + timedelta(days=i)
            row = last_known.copy()
            
            # Update date features
            row["Date"] = pred_date
            row["Year"] = pred_date.year
            row["Month"] = pred_date.month
            row["Day"] = pred_date.day
            row["DayOfWeek"] = pred_date.weekday()
            row["DayOfYear"] = pred_date.timetuple().tm_yday
            row["WeekOfYear"] = pred_date.isocalendar().week
            row["Is_Weekend"] = 1 if row["DayOfWeek"] >= 5 else 0
            
            # Add some seasonal variation to weather parameters
            seasonal_adj = np.sin(2 * np.pi * row["DayOfYear"] / 365.25)
            row["T2M"] += np.random.normal(0, 1)
            row["ALLSKY_SFC_SW_DWN"] += seasonal_adj * 0.5 + np.random.normal(0, 0.2)
            row["ALLSKY_SFC_SW_DWN"] = max(0, row["ALLSKY_SFC_SW_DWN"])
            
            # Make prediction
            X = ensure_feature_shape(pd.DataFrame([row]))
            pred_output = float(model.predict(X)[0])
            pred_output = max(0, min(pred_output, solar_noct))  # Bound prediction
            
            # Update row for next iteration
            row["Solar_Power_Output"] = pred_output
            last_known = row.copy()
            
            forecast.append({
                "date": str(pred_date),
                "day_of_week": pred_date.strftime("%A"),
                "temperature": f"{round(row['T2M'], 1)}°C",
                "humidity": f"{round(row['RH2M'], 1)}%",
                "predicted_power": f"{round(pred_output * 1000, 2)} kWh",
                "confidence": "medium" if data_source != "SYNTHETIC" else "low"
            })
        
        return {
            "latitude": lat,
            "longitude": lon,
            "city": city,
            "forecast_horizon": "15 days",
            "data_source": data_source,
            "solar_noct": solar_noct,
            "forecast": forecast,
            "generated_at": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Forecast error: {e}")
        raise HTTPException(status_code=500, detail=f"Forecast generation failed: {str(e)}")

# -------------------------------
# API documentation endpoint
# -------------------------------
@app.get("/")
async def root():
    """API documentation"""
    return {
        "message": "Solar Power Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "GET - Predict solar output for today",
            "/forecast15": "POST - Generate 15-day forecast", 
            "/health": "GET - Health check",
            "/docs": "GET - Interactive API documentation"
        },
        "features": [
            "Multiple weather data sources with fallbacks",
            "Synthetic data generation when APIs fail",
            "Robust error handling and logging",
            "Confidence scoring based on data quality"
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)