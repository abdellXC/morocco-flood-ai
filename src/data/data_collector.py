"""
Data Collector for Morocco Flood Prediction AI
Fetches weather data from Open-Meteo API (free, no API key required)
"""
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import time
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import (
    load_config, get_morocco_cities, get_flood_risk_zones,
    RAW_DATA_DIR
)

class MoroccoWeatherDataCollector:
    """Collects historical and forecast weather data for Morocco"""
    
    def __init__(self):
        self.config = load_config()
        self.api_config = self.config['api']['open_meteo']
        self.base_url = self.api_config['base_url']
        self.forecast_url = self.api_config['forecast_url']
        self.variables = self.api_config['variables']
        self.cities = get_morocco_cities()
        self.flood_zones = get_flood_risk_zones()
        
    def fetch_historical_data(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        city_name: str = "Unknown"
    ) -> pd.DataFrame:
        """
        Fetch historical weather data from Open-Meteo API
        
        Args:
            lat: Latitude
            lon: Longitude
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            city_name: Name of the city for reference
            
        Returns:
            DataFrame with weather data
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(self.variables),
            "timezone": "Africa/Casablanca"
        }
        
        try:
            print(f"Fetching data for {city_name} ({lat}, {lon})...")
            response = requests.get(self.base_url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            
            # Parse hourly data
            hourly = data.get('hourly', {})
            df = pd.DataFrame({
                'datetime': pd.to_datetime(hourly.get('time', [])),
                'city': city_name,
                'latitude': lat,
                'longitude': lon,
                'temperature_2m': hourly.get('temperature_2m', []),
                'relative_humidity_2m': hourly.get('relative_humidity_2m', []),
                'dew_point_2m': hourly.get('dew_point_2m', []),
                'precipitation': hourly.get('precipitation', []),
                'rain': hourly.get('rain', []),
                'snowfall': hourly.get('snowfall', []),
                'surface_pressure': hourly.get('surface_pressure', []),
                'wind_speed_10m': hourly.get('wind_speed_10m', []),
                'wind_direction_10m': hourly.get('wind_direction_10m', []),
                'soil_moisture_0_to_7cm': hourly.get('soil_moisture_0_to_7cm', []),
                'soil_moisture_7_to_28cm': hourly.get('soil_moisture_7_to_28cm', [])
            })
            
            print(f"  -> Fetched {len(df)} hourly records")
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for {city_name}: {e}")
            return pd.DataFrame()
    
    def fetch_forecast_data(
        self,
        lat: float,
        lon: float,
        city_name: str = "Unknown"
    ) -> pd.DataFrame:
        """
        Fetch weather forecast data from Open-Meteo API
        
        Args:
            lat: Latitude
            lon: Longitude
            city_name: Name of the city for reference
            
        Returns:
            DataFrame with forecast data
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(self.variables),
            "forecast_days": 16,
            "timezone": "Africa/Casablanca"
        }
        
        try:
            print(f"Fetching forecast for {city_name} ({lat}, {lon})...")
            response = requests.get(self.forecast_url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
            
            hourly = data.get('hourly', {})
            df = pd.DataFrame({
                'datetime': pd.to_datetime(hourly.get('time', [])),
                'city': city_name,
                'latitude': lat,
                'longitude': lon,
                'temperature_2m': hourly.get('temperature_2m', []),
                'relative_humidity_2m': hourly.get('relative_humidity_2m', []),
                'dew_point_2m': hourly.get('dew_point_2m', []),
                'precipitation': hourly.get('precipitation', []),
                'rain': hourly.get('rain', []),
                'snowfall': hourly.get('snowfall', []),
                'surface_pressure': hourly.get('surface_pressure', []),
                'wind_speed_10m': hourly.get('wind_speed_10m', []),
                'wind_direction_10m': hourly.get('wind_direction_10m', []),
                'soil_moisture_0_to_7cm': hourly.get('soil_moisture_0_to_7cm', []),
                'soil_moisture_7_to_28cm': hourly.get('soil_moisture_7_to_28cm', [])
            })
            
            print(f"  -> Fetched {len(df)} hourly forecast records")
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching forecast for {city_name}: {e}")
            return pd.DataFrame()
    
    def collect_all_historical(
        self,
        start_date: str = "2015-01-01",
        end_date: Optional[str] = None,
        include_flood_zones: bool = True
    ) -> pd.DataFrame:
        """
        Collect historical data for all cities and flood zones
        
        Args:
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD), defaults to today
            include_flood_zones: Whether to include flood risk zones
            
        Returns:
            Combined DataFrame with all data
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        all_data = []
        locations = self.cities.copy()
        
        if include_flood_zones:
            for zone in self.flood_zones:
                locations.append({
                    'name': zone['name'],
                    'lat': zone['lat'],
                    'lon': zone['lon'],
                    'region': 'Flood Risk Zone'
                })
        
        for i, location in enumerate(locations):
            print(f"\n[{i+1}/{len(locations)}] Processing {location['name']}...")
            
            df = self.fetch_historical_data(
                lat=location['lat'],
                lon=location['lon'],
                start_date=start_date,
                end_date=end_date,
                city_name=location['name']
            )
            
            if not df.empty:
                df['region'] = location.get('region', 'Unknown')
                all_data.append(df)
            
            # Rate limiting
            time.sleep(0.5)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            print(f"\n=== Total records collected: {len(combined_df)} ===")
            return combined_df
        
        return pd.DataFrame()
    
    def save_data(self, df: pd.DataFrame, filename: str) -> Path:
        """Save DataFrame to CSV file"""
        filepath = RAW_DATA_DIR / filename
        df.to_csv(filepath, index=False)
        print(f"Data saved to: {filepath}")
        return filepath
    
    def load_data(self, filename: str) -> pd.DataFrame:
        """Load DataFrame from CSV file"""
        filepath = RAW_DATA_DIR / filename
        if filepath.exists():
            return pd.read_csv(filepath, parse_dates=['datetime'])
        return pd.DataFrame()


class FloodEventCollector:
    """Collects and manages historical flood event data for training labels"""
    
    # Historical flood events in Morocco (for training)
    HISTORICAL_FLOODS = [
        {"date": "2014-11-28", "location": "Guelmim", "severity": 5, "deaths": 32, "region": "Guelmim-Oued Noun"},
        {"date": "2014-11-29", "location": "Agadir", "severity": 4, "deaths": 0, "region": "Souss-Massa"},
        {"date": "2017-01-01", "location": "Tiznit", "severity": 3, "deaths": 2, "region": "Souss-Massa"},
        {"date": "2018-10-28", "location": "Casablanca", "severity": 3, "deaths": 0, "region": "Casablanca-Settat"},
        {"date": "2019-12-02", "location": "Tangier", "severity": 3, "deaths": 1, "region": "Tanger-Tétouan-Al Hoceïma"},
        {"date": "2020-01-15", "location": "Agadir", "severity": 2, "deaths": 0, "region": "Souss-Massa"},
        {"date": "2021-09-09", "location": "Rabat", "severity": 2, "deaths": 0, "region": "Rabat-Salé-Kénitra"},
        {"date": "2022-01-18", "location": "Safi", "severity": 3, "deaths": 1, "region": "Marrakech-Safi"},
        {"date": "2022-12-13", "location": "Casablanca", "severity": 3, "deaths": 0, "region": "Casablanca-Settat"},
        {"date": "2023-09-08", "location": "Marrakech", "severity": 4, "deaths": 0, "region": "Marrakech-Safi"},  # Earthquake-related
        {"date": "2023-11-15", "location": "Agadir", "severity": 3, "deaths": 0, "region": "Souss-Massa"},
        {"date": "2024-01-10", "location": "Tangier", "severity": 2, "deaths": 0, "region": "Tanger-Tétouan-Al Hoceïma"},
    ]
    
    @classmethod
    def get_flood_events(cls) -> pd.DataFrame:
        """Get historical flood events as DataFrame"""
        return pd.DataFrame(cls.HISTORICAL_FLOODS)
    
    @classmethod
    def create_flood_labels(
        cls,
        weather_df: pd.DataFrame,
        thresholds: Dict[str, float] = None
    ) -> pd.DataFrame:
        """
        Create flood risk labels based on weather conditions
        
        Args:
            weather_df: DataFrame with weather data
            thresholds: Dictionary of flood thresholds
            
        Returns:
            DataFrame with flood risk labels added
        """
        if thresholds is None:
            thresholds = {
                'low_risk': 20,
                'moderate_risk': 40,
                'high_risk': 60,
                'extreme_risk': 80
            }
        
        df = weather_df.copy()
        
        # Calculate daily aggregations from hourly data
        daily_df = df.groupby([
            pd.Grouper(key='datetime', freq='D'),
            'city', 'latitude', 'longitude', 'region'
        ]).agg({
            'precipitation': 'sum',
            'rain': 'sum',
            'temperature_2m': ['mean', 'max', 'min'],
            'relative_humidity_2m': 'mean',
            'soil_moisture_0_to_7cm': 'mean',
            'soil_moisture_7_to_28cm': 'mean',
            'wind_speed_10m': 'mean',
            'surface_pressure': 'mean'
        }).reset_index()
        
        # Flatten column names
        daily_df.columns = [
            '_'.join(col).strip('_') if isinstance(col, tuple) else col 
            for col in daily_df.columns
        ]
        
        # Create flood risk labels
        def classify_risk(row):
            precip = row['precipitation_sum']
            soil_moisture = row['soil_moisture_0_to_7cm_mean']
            
            # Combined risk assessment
            if precip >= thresholds['extreme_risk'] or soil_moisture > 0.9:
                return 4  # Extreme
            elif precip >= thresholds['high_risk'] or soil_moisture > 0.85:
                return 3  # High
            elif precip >= thresholds['moderate_risk'] or soil_moisture > 0.75:
                return 2  # Moderate
            elif precip >= thresholds['low_risk']:
                return 1  # Low
            else:
                return 0  # No risk
        
        daily_df['flood_risk'] = daily_df.apply(classify_risk, axis=1)
        
        return daily_df


def main():
    """Main function to collect and save weather data"""
    print("=" * 60)
    print("Morocco Flood Prediction AI - Data Collection")
    print("=" * 60)
    
    collector = MoroccoWeatherDataCollector()
    
    # Collect historical data for the past 5 years
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5*365)
    
    print(f"\nCollecting data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    
    # Collect data
    df = collector.collect_all_historical(
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        include_flood_zones=True
    )
    
    if not df.empty:
        # Save raw data
        filename = f"morocco_weather_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.csv"
        collector.save_data(df, filename)
        
        # Create labeled dataset
        print("\nCreating flood risk labels...")
        labeled_df = FloodEventCollector.create_flood_labels(df)
        
        labeled_filename = f"morocco_flood_labeled_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.csv"
        collector.save_data(labeled_df, labeled_filename)
        
        print("\n" + "=" * 60)
        print("Data collection completed!")
        print(f"Raw data: {filename}")
        print(f"Labeled data: {labeled_filename}")
        print("=" * 60)
        
        return df, labeled_df
    
    return None, None


if __name__ == "__main__":
    main()
