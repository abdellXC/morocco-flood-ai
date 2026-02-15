"""
Data Preprocessor for Morocco Flood Prediction AI
Handles feature engineering, normalization, and sequence creation for ML models
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import (
    load_config, get_model_config, PROCESSED_DATA_DIR, MODELS_DIR
)


class FloodDataPreprocessor:
    """Preprocesses weather data for flood prediction models"""
    
    def __init__(self):
        self.config = load_config()
        self.model_config = get_model_config()
        self.sequence_length = self.model_config['sequence_length']
        self.feature_scaler = StandardScaler()
        self.target_scaler = MinMaxScaler()
        self.features = self.model_config['features']
        self.training_config = self.model_config['training']
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional features for flood prediction
        
        Args:
            df: DataFrame with daily weather data
            
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Ensure datetime
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df = df.sort_values(['city', 'datetime'])
        
        # Rolling statistics for precipitation (by city)
        for window in [3, 7, 14, 30]:
            df[f'rain_{window}d_sum'] = df.groupby('city')['precipitation'].transform(
                lambda x: x.rolling(window=window, min_periods=1).sum()
            )
            df[f'rain_{window}d_mean'] = df.groupby('city')['precipitation'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df[f'rain_{window}d_max'] = df.groupby('city')['precipitation'].transform(
                lambda x: x.rolling(window=window, min_periods=1).max()
            )
        
        # Soil moisture features
        if 'soil_moisture_0_to_7cm_mean' in df.columns:
            df['soil_moisture_avg'] = (
                df['soil_moisture_0_to_7cm_mean'] + 
                df.get('soil_moisture_7_to_28cm_mean', df['soil_moisture_0_to_7cm_mean'])
            ) / 2
            
            # Soil saturation indicator
            df['soil_saturation'] = (df['soil_moisture_avg'] > 0.85).astype(int)
        
        # Temperature features
        if 'temperature_2m_mean' in df.columns:
            df['temp_range'] = df.get('temperature_2m_max', df['temperature_2m_mean']) - \
                              df.get('temperature_2m_min', df['temperature_2m_mean'])
        
        # Precipitation anomaly (deviation from 30-day mean)
        df['precipitation_anomaly'] = df['precipitation'] - df['rain_30d_mean']
        
        # Intensity indicators
        df['heavy_rain_day'] = (df['precipitation'] > 20).astype(int)
        df['extreme_rain_day'] = (df['precipitation'] > 50).astype(int)
        
        # Cumulative rain intensity
        df['cumulative_intensity'] = (
            df['rain_3d_sum'] * 0.4 +
            df['rain_7d_sum'] * 0.3 +
            df['rain_14d_sum'] * 0.2 +
            df['rain_30d_sum'] * 0.1
        )
        
        # Seasonal features
        if 'datetime' in df.columns:
            df['month'] = df['datetime'].dt.month
            df['day_of_year'] = df['datetime'].dt.dayofyear
            df['season'] = df['month'] % 12 // 3  # 0: Winter, 1: Spring, 2: Summer, 3: Fall
            
            # Rainy season indicator (Morocco: Nov-Apr)
            df['rainy_season'] = df['month'].isin([11, 12, 1, 2, 3, 4]).astype(int)
        
        # Fill NaN values
        df = df.fillna(method('ffill').fillna(method='bfill'))
        
        return df
    
    def prepare_sequences(
        self,
        df: pd.DataFrame,
        target_column: str = 'flood_risk'
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Create sequences for LSTM/Time Series models
        
        Args:
            df: DataFrame with features
            target_column: Name of the target column
            
        Returns:
            X: Feature sequences (samples, timesteps, features)
            y: Target values
            cities: List of city names for each sample
        """
        df = df.copy()
        
        # Select feature columns
        feature_columns = [
            'precipitation', 'rain_3d_sum', 'rain_7d_sum', 'rain_14d_sum', 'rain_30d_sum',
            'temperature_2m_mean', 'relative_humidity_2m_mean',
            'soil_moisture_avg', 'soil_saturation', 'surface_pressure_mean',
            'wind_speed_10m_mean', 'precipitation_anomaly',
            'heavy_rain_day', 'extreme_rain_day', 'cumulative_intensity',
            'rainy_season', 'month', 'day_of_year'
        ]
        
        # Filter available columns
        available_features = [col for col in feature_columns if col in df.columns]
        
        X_sequences = []
        y_sequences = []
        city_sequences = []
        
        # Create sequences for each city
        for city in df['city'].unique():
            city_df = df[df['city'] == city].sort_values('datetime').reset_index(drop=True)
            
            if len(city_df) < self.sequence_length + 1:
                continue
            
            # Scale features
            feature_data = city_df[available_features].values
            
            # Scale target
            if target_column in city_df.columns:
                target_data = city_df[target_column].values
            else:
                continue
            
            # Create sequences
            for i in range(len(city_df) - self.sequence_length):
                X_sequences.append(feature_data[i:i+self.sequence_length])
                y_sequences.append(target_data[i+self.sequence_length])
                city_sequences.append(city)
        
        X = np.array(X_sequences)
        y = np.array(y_sequences)
        
        print(f"Created {len(X)} sequences with shape: {X.shape}")
        
        return X, y, city_sequences
    
    def prepare_tabular(
        self,
        df: pd.DataFrame,
        target_column: str = 'flood_risk'
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare tabular data for Random Forest / XGBoost models
        
        Args:
            df: DataFrame with features
            target_column: Name of the target column
            
        Returns:
            X: Feature DataFrame
            y: Target Series
        """
        df = df.copy()
        
        # Feature columns for tabular models
        feature_columns = [
            'precipitation', 'rain_3d_sum', 'rain_7d_sum', 'rain_14d_sum', 'rain_30d_sum',
            'rain_3d_max', 'rain_7d_max', 'rain_14d_max',
            'temperature_2m_mean', 'relative_humidity_2m_mean',
            'soil_moisture_avg', 'soil_saturation',
            'surface_pressure_mean', 'wind_speed_10m_mean',
            'precipitation_anomaly', 'heavy_rain_day', 'extreme_rain_day',
            'cumulative_intensity', 'rainy_season', 'month',
            'latitude', 'longitude'
        ]
        
        # Filter available columns
        available_features = [col for col in feature_columns if col in df.columns]
        
        X = df[available_features]
        y = df[target_column] if target_column in df.columns else None
        
        return X, y
    
    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = None,
        val_size: float = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets
        
        Args:
            X: Features
            y: Targets
            test_size: Proportion for test set
            val_size: Proportion for validation set (from training data)
            
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        if test_size is None:
            test_size = self.training_config['test_size']
        if val_size is None:
            val_size = self.training_config['validation_size']
        
        # First split: train+val and test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.training_config['random_state'],
            stratify=y if len(np.unique(y)) > 1 else None
        )
        
        # Second split: train and val
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=val_ratio,
            random_state=self.training_config['random_state'],
            stratify=y_train_val if len(np.unique(y_train_val)) > 1 else None
        )
        
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def normalize_features(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray = None,
        X_test: np.ndarray = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Normalize features using StandardScaler
        
        Args:
            X_train: Training features
            X_val: Validation features
            X_test: Test features
            
        Returns:
            Normalized feature arrays
        """
        # Reshape for scaling if needed (for sequences)
        original_shape = X_train.shape
        if len(original_shape) == 3:
            X_train_reshaped = X_train.reshape(-1, original_shape[-1])
        else:
            X_train_reshaped = X_train
        
        # Fit scaler on training data
        self.feature_scaler.fit(X_train_reshaped)
        
        # Transform training data
        X_train_scaled = self.feature_scaler.transform(X_train_reshaped)
        if len(original_shape) == 3:
            X_train_scaled = X_train_scaled.reshape(original_shape)
        
        # Transform validation and test data
        X_val_scaled = None
        X_test_scaled = None
        
        if X_val is not None:
            val_shape = X_val.shape
            if len(val_shape) == 3:
                X_val_reshaped = X_val.reshape(-1, val_shape[-1])
            else:
                X_val_reshaped = X_val
            
            X_val_scaled = self.feature_scaler.transform(X_val_reshaped)
            if len(val_shape) == 3:
                X_val_scaled = X_val_scaled.reshape(val_shape)
        
        if X_test is not None:
            test_shape = X_test.shape
            if len(test_shape) == 3:
                X_test_reshaped = X_test.reshape(-1, test_shape[-1])
            else:
                X_test_reshaped = X_test
            
            X_test_scaled = self.feature_scaler.transform(X_test_reshaped)
            if len(test_shape) == 3:
                X_test_scaled = X_test_scaled.reshape(test_shape)
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def save_scalers(self, prefix: str = "flood"):
        """Save scalers for later use"""
        joblib.dump(self.feature_scaler, MODELS_DIR / f"{prefix}_feature_scaler.pkl")
        joblib.dump(self.target_scaler, MODELS_DIR / f"{prefix}_target_scaler.pkl")
        print(f"Scalers saved to {MODELS_DIR}")
    
    def load_scalers(self, prefix: str = "flood"):
        """Load saved scalers"""
        self.feature_scaler = joblib.load(MODELS_DIR / f"{prefix}_feature_scaler.pkl")
        self.target_scaler = joblib.load(MODELS_DIR / f"{prefix}_target_scaler.pkl")
        print(f"Scalers loaded from {MODELS_DIR}")
    
    def process_pipeline(
        self,
        df: pd.DataFrame,
        model_type: str = 'tabular',
        target_column: str = 'flood_risk'
    ) -> Dict:
        """
        Complete preprocessing pipeline
        
        Args:
            df: Raw DataFrame
            model_type: 'tabular' or 'sequence'
            target_column: Name of target column
            
        Returns:
            Dictionary with processed data
        """
        print("Starting preprocessing pipeline...")
        
        # Step 1: Feature engineering
        print("1. Engineering features...")
        df = self.engineer_features(df)
        
        # Step 2: Prepare data based on model type
        print(f"2. Preparing {model_type} data...")
        if model_type == 'sequence':
            X, y, cities = self.prepare_sequences(df, target_column)
        else:
            X, y = self.prepare_tabular(df, target_column)
            cities = df['city'].values
        
        # Step 3: Split data
        print("3. Splitting data...")
        if model_type == 'sequence':
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(X, y)
        else:
            X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
                X.values if hasattr(X, 'values') else X, 
                y.values if hasattr(y, 'values') else y
            )
        
        # Step 4: Normalize
        print("4. Normalizing features...")
        X_train, X_val, X_test = self.normalize_features(X_train, X_val, X_test)
        
        # Step 5: Save scalers
        self.save_scalers()
        
        result = {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'cities': cities,
            'processed_df': df
        }
        
        print("Preprocessing complete!")
        return result


def main():
    """Test the preprocessor"""
    print("=" * 60)
    print("Morocco Flood Prediction AI - Data Preprocessor")
    print("=" * 60)
    
    # Load sample data if available
    from src.data.data_collector import MoroccoWeatherDataCollector
    
    collector = MoroccoWeatherDataCollector()
    
    # Try to load existing data or collect new data
    data_files = list(Path('data/raw').glob('morocco_flood_labeled_*.csv'))
    
    if data_files:
        latest_file = max(data_files, key=lambda x: x.stat().st_mtime)
        print(f"\nLoading data from: {latest_file}")
        df = pd.read_csv(latest_file, parse_dates=['datetime'])
    else:
        print("\nNo existing data found. Collecting sample data...")
        # Collect a smaller dataset for testing
        df = collector.fetch_historical_data(
            lat=33.5731, lon=-7.5898,
            start_date="2020-01-01",
            end_date="2024-01-01",
            city_name="Casablanca"
        )
        
        if not df.empty:
            from src.data.data_collector import FloodEventCollector
            df = FloodEventCollector.create_flood_labels(df)
    
    if not df.empty:
        # Run preprocessing pipeline
        preprocessor = FloodDataPreprocessor()
        
        # Process for tabular models
        print("\n--- Processing for Tabular Models ---")
        tabular_data = preprocessor.process_pipeline(df, model_type='tabular')
        
        # Process for sequence models
        print("\n--- Processing for Sequence Models ---")
        sequence_data = preprocessor.process_pipeline(df, model_type='sequence')
        
        print("\n" + "=" * 60)
        print("Preprocessing completed successfully!")
        print(f"Tabular data shape: {tabular_data['X_train'].shape}")
        print(f"Sequence data shape: {sequence_data['X_train'].shape}")
        print("=" * 60)
        
        return tabular_data, sequence_data
    
    return None, None


if __name__ == "__main__":
    main()
