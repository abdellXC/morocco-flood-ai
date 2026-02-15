"""
Prediction Module for Morocco Flood Prediction AI
Provides real-time flood risk predictions
"""
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, get_morocco_cities, get_flood_thresholds, MODELS_DIR
from src.data.data_collector import MoroccoWeatherDataCollector
from src.data.preprocessor import FloodDataPreprocessor


class FloodRiskPredictor:
    """Makes flood risk predictions using trained models"""
    
    FLOOD_LABELS = {
        0: "No Risk",
        1: "Low Risk",
        2: "Moderate Risk",
        3: "High Risk",
        4: "Extreme Risk"
    }
    
    RISK_COLORS = {
        0: "#28a745",  # Green
        1: "#17a2b8",  # Cyan
        2: "#ffc107",  # Yellow
        3: "#fd7e14",  # Orange
        4: "#dc3545"   # Red
    }
    
    def __init__(self, model_type: str = 'random_forest'):
        self.config = load_config()
        self.model_type = model_type
        self.model = None
        self.preprocessor = FloodDataPreprocessor()
        self.collector = MoroccoWeatherDataCollector()
        self.thresholds = get_flood_thresholds()
        
        # Try to load the model
        self._load_model()
    
    def _load_model(self):
        """Load trained model from disk"""
        model_path = MODELS_DIR / f"{self.model_type}_model.pkl"
        
        if model_path.exists():
            self.model = joblib.load(model_path)
            print(f"Loaded {self.model_type} model from {model_path}")
        else:
            print(f"Warning: Model file not found at {model_path}")
            print("Training a new model or loading backup...")
            self._train_basic_model()
    
    def _train_basic_model(self):
        """Train a basic model if no trained model exists"""
        from sklearn.ensemble import RandomForestClassifier
        print("Training basic RandomForest model...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        
        # Load preprocessor
        try:
            self.preprocessor.load_scalers()
        except:
            print("No scalers found, will fit on new data")
    
    def predict_for_city(
        self,
        city_name: str,
        days_ahead: int = 1
    ) -> Dict:
        """
        Make flood risk prediction for a specific city
        
        Args:
            city_name: Name of the city
            days_ahead: Number of days to predict ahead (1-7)
            
        Returns:
            Dictionary with prediction results
        """
        # Get city coordinates
        cities = get_morocco_cities()
        city_info = None
        
        for city in cities:
            if city['name'].lower() == city_name.lower():
                city_info = city
                break
        
        if city_info is None:
            raise ValueError(f"City '{city_name}' not found in Morocco cities list")
        
        # Fetch recent forecast data
        forecast_df = self.collector.fetch_forecast_data(
            lat=city_info['lat'],
            lon=city_info['lon'],
            city_name=city_info['name']
        )
        
        if forecast_df.empty:
            raise ValueError(f"Could not fetch forecast data for {city_name}")
        
        # Process and create features
        processed_df = self.preprocessor.engineer_features(forecast_df)
        
        # Create daily aggregation
        daily_df = processed_df.groupby([
            pd.Grouper(key='datetime', freq='D')
        ]).agg({
            'precipitation': 'sum',
            'temperature_2m': 'mean',
            'relative_humidity_2m': 'mean',
            'soil_moisture_0_to_7cm': 'mean',
            'soil_moisture_7_to_28cm': 'mean',
            'wind_speed_10m': 'mean',
            'surface_pressure': 'mean'
        }).reset_index()
        
        # Feature engineering for prediction
        daily_df['rain_3d_sum'] = daily_df['precipitation'].rolling(3, min_periods=1).sum()
        daily_df['rain_7d_sum'] = daily_df['precipitation'].rolling(7, min_periods=1).sum()
        daily_df['soil_moisture_avg'] = daily_df['soil_moisture_0_to_7cm']
        daily_df['soil_saturation'] = (daily_df['soil_moisture_avg'] > 0.85).astype(int)
        daily_df['heavy_rain_day'] = (daily_df['precipitation'] > 20).astype(int)
        daily_df['rainy_season'] = daily_df['datetime'].dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
        daily_df['month'] = daily_df['datetime'].dt.month
        daily_df['latitude'] = city_info['lat']
        daily_df['longitude'] = city_info['lon']
        
        # Fill NaN
        daily_df = daily_df.fillna(0)
        
        # Select features for prediction
        feature_columns = [
            'precipitation', 'rain_3d_sum', 'rain_7d_sum',
            'temperature_2m', 'relative_humidity_2m',
            'soil_moisture_avg', 'soil_saturation',
            'surface_pressure', 'wind_speed_10m',
            'heavy_rain_day', 'rainy_season', 'month',
            'latitude', 'longitude'
        ]
        
        available_features = [col for col in feature_columns if col in daily_df.columns]
        X = daily_df[available_features].values
        
        # Make prediction
        if days_ahead <= len(daily_df):
            X_pred = X[days_ahead - 1:days_ahead]
            
            prediction = self.model.predict(X_pred)[0]
            probability = self.model.predict_proba(X_pred)[0]
            
            pred_date = daily_df.iloc[days_ahead - 1]['datetime']
        else:
            # Use last available data
            X_pred = X[-1:].reshape(1, -1)
            prediction = self.model.predict(X_pred)[0]
            probability = self.model.predict_proba(X_pred)[0]
            pred_date = daily_df.iloc[-1]['datetime']
        
        # Build result
        result = {
            'city': city_name,
            'region': city_info.get('region', 'Unknown'),
            'coordinates': {
                'lat': city_info['lat'],
                'lon': city_info['lon']
            },
            'prediction_date': pred_date.strftime('%Y-%m-%d'),
            'days_ahead': days_ahead,
            'flood_risk_level': int(prediction),
            'flood_risk_label': self.FLOOD_LABELS.get(int(prediction), "Unknown"),
            'risk_color': self.RISK_COLORS.get(int(prediction), "#6c757d"),
            'probabilities': {
                self.FLOOD_LABELS[i]: float(prob)
                for i, prob in enumerate(probability)
            },
            'weather_conditions': {
                'precipitation_mm': float(daily_df.iloc[min(days_ahead-1, len(daily_df)-1)]['precipitation']),
                'temperature_c': float(daily_df.iloc[min(days_ahead-1, len(daily_df)-1)]['temperature_2m']),
                'humidity_percent': float(daily_df.iloc[min(days_ahead-1, len(daily_df)-1)]['relative_humidity_2m']),
                'soil_moisture': float(daily_df.iloc[min(days_ahead-1, len(daily_df)-1)]['soil_moisture_avg'])
            }
        }
        
        return result
    
    def predict_all_cities(self, days_ahead: int = 1) -> List[Dict]:
        """Make predictions for all major cities in Morocco"""
        cities = get_morocco_cities()
        predictions = []
        
        for city in cities:
            try:
                pred = self.predict_for_city(city['name'], days_ahead)
                predictions.append(pred)
                print(f"  {city['name']}: {pred['flood_risk_label']}")
            except Exception as e:
                print(f"  Error for {city['name']}: {str(e)}")
                predictions.append({
                    'city': city['name'],
                    'error': str(e)
                })
        
        return predictions
    
    def get_high_risk_areas(self, threshold: int = 2) -> List[Dict]:
        """Get list of areas with high flood risk"""
        all_predictions = self.predict_all_cities()
        
        high_risk = [
            pred for pred in all_predictions
            if pred.get('flood_risk_level', 0) >= threshold
        ]
        
        return sorted(high_risk, key=lambda x: x.get('flood_risk_level', 0), reverse=True)


# For command line usage
def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Morocco Flood Risk Prediction')
    parser.add_argument('--city', type=str, default=None,
                       help='City name for prediction')
    parser.add_argument('--all', action='store_true',
                       help='Predict for all cities')
    parser.add_argument('--days', type=int, default=1,
                       help='Days ahead to predict (1-7)')
    parser.add_argument('--model', type=str, default='random_forest',
                       choices=['random_forest', 'xgboost'],
                       help='Model type to use')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("    MOROCCO FLOOD RISK PREDICTION")
    print("=" * 60)
    
    predictor = FloodRiskPredictor(model_type=args.model)
    
    if args.all:
        print(f"\nPredicting flood risk for all cities ({args.days} day(s) ahead)...")
        predictions = predictor.predict_all_cities(args.days)
        
        print("\n" + "-" * 60)
        print("SUMMARY:")
        print("-" * 60)
        
        for pred in predictions:
            if 'error' not in pred:
                print(f"  {pred['city']}: {pred['flood_risk_label']}")
        
        # High risk areas
        high_risk = predictor.get_high_risk_areas()
        if high_risk:
            print("\n⚠️  HIGH RISK AREAS:")
            for area in high_risk:
                print(f"  - {area['city']}: {area['flood_risk_label']}")
        
    elif args.city:
        print(f"\nPredicting for {args.city} ({args.days} day(s) ahead)...")
        result = predictor.predict_for_city(args.city, args.days)
        
        print("\n" + "-" * 60)
        print(f"PREDICTION for {result['city']}:")
        print("-" * 60)
        print(f"  Date: {result['prediction_date']}")
        print(f"  Risk Level: {result['flood_risk_label']}")
        print(f"  Precipitation: {result['weather_conditions']['precipitation_mm']:.1f} mm")
        print(f"  Temperature: {result['weather_conditions']['temperature_c']:.1f}°C")
        print(f"  Humidity: {result['weather_conditions']['humidity_percent']:.1f}%")
        print(f"  Soil Moisture: {result['weather_conditions']['soil_moisture']:.2f}")
        
    else:
        print("\nPlease specify --city <name> or --all")
        print("\nAvailable cities:")
        for city in get_morocco_cities():
            print(f"  - {city['name']}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
