"""
FastAPI Web API for Morocco Flood Prediction AI
Provides REST endpoints for flood risk predictions
"""
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.utils.config import get_morocco_cities, get_flood_thresholds
from predict import FloodRiskPredictor

# Initialize FastAPI app
app = FastAPI(
    title="Morocco Flood Prediction API",
    description="AI-powered flood risk prediction for Morocco",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor
predictor = FloodRiskPredictor(model_type='random_forest')


# Response Models
class WeatherConditions(BaseModel):
    precipitation_mm: float = Field(..., description="Precipitation in mm")
    temperature_c: float = Field(..., description="Temperature in Celsius")
    humidity_percent: float = Field(..., description="Relative humidity percentage")
    soil_moisture: float = Field(..., description="Soil moisture level (0-1)")


class Coordinates(BaseModel):
    lat: float = Field(..., description="Latitude")
    lon: float = Field(..., description="Longitude")


class FloodPrediction(BaseModel):
    city: str = Field(..., description="City name")
    region: str = Field(..., description="Region name")
    coordinates: Coordinates
    prediction_date: str = Field(..., description="Date of prediction")
    days_ahead: int = Field(..., description="Days ahead prediction")
    flood_risk_level: int = Field(..., ge=0, le=4, description="Risk level (0-4)")
    flood_risk_label: str = Field(..., description="Risk label")
    risk_color: str = Field(..., description="Risk color code")
    probabilities: Dict[str, float] = Field(..., description="Probability distribution")
    weather_conditions: WeatherConditions


class CityInfo(BaseModel):
    name: str
    lat: float
    lon: float
    region: str


# API Endpoints
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": "Morocco Flood Prediction API",
        "version": "1.0.0",
        "description": "AI-powered flood risk prediction for Morocco",
        "endpoints": {
            "/predict/{city}": "Get flood prediction for a specific city",
            "/predict/all": "Get predictions for all cities",
            "/cities": "List all available cities",
            "/health": "Health check endpoint"
        }
    }


@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": predictor.model is not None
    }


@app.get("/cities", response_model=List[CityInfo], tags=["Data"])
async def list_cities():
    """List all available cities in Morocco"""
    cities = get_morocco_cities()
    return [
        CityInfo(
            name=city['name'],
            lat=city['lat'],
            lon=city['lon'],
            region=city.get('region', 'Unknown')
        )
        for city in cities
    ]


@app.get("/predict/{city}", response_model=FloodPrediction, tags=["Prediction"])
async def predict_city(
    city: str,
    days_ahead: int = Query(1, ge=1, le=7, description="Days ahead to predict (1-7)")
):
    """
    Get flood risk prediction for a specific city
    
    - **city**: Name of the city (e.g., "Casablanca", "Rabat")
    - **days_ahead**: Number of days to predict ahead (1-7)
    """
    try:
        result = predictor.predict_for_city(city, days_ahead)
        return FloodPrediction(**result)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/predict/all", tags=["Prediction"])
async def predict_all_cities(
    days_ahead: int = Query(1, ge=1, le=7, description="Days ahead to predict (1-7)")
):
    """
    Get flood risk predictions for all major cities in Morocco
    
    - **days_ahead**: Number of days to predict ahead (1-7)
    """
    try:
        predictions = predictor.predict_all_cities(days_ahead)
        return {
            "prediction_date": datetime.now().strftime('%Y-%m-%d'),
            "days_ahead": days_ahead,
            "total_cities": len(predictions),
            "predictions": predictions
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/risk/high", tags=["Prediction"])
async def get_high_risk_areas(
    threshold: int = Query(2, ge=1, le=4, description="Minimum risk level threshold")
):
    """
    Get areas with high flood risk
    
    - **threshold**: Minimum risk level to consider (1-4)
    """
    try:
        high_risk = predictor.get_high_risk_areas(threshold)
        return {
            "threshold": threshold,
            "count": len(high_risk),
            "high_risk_areas": high_risk
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error: {str(e)}")


@app.get("/thresholds", tags=["Data"])
async def get_thresholds():
    """Get flood risk threshold definitions"""
    thresholds = get_flood_thresholds()
    return {
        "thresholds": thresholds,
        "labels": predictor.FLOOD_LABELS,
        "colors": predictor.RISK_COLORS
    }


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get information about the loaded model"""
    return {
        "model_type": predictor.model_type,
        "model_loaded": predictor.model is not None,
        "model_class": type(predictor.model).__name__ if predictor.model else None
    }


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": f"Internal server error: {str(exc)}"}
    )


# Run with: uvicorn api:app --reload --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
