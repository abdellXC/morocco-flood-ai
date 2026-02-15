"""
Demo script for Morocco Flood Prediction AI
Shows how to use the system for data collection, training, and prediction
"""
import os
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_collector import MoroccoWeatherDataCollector, FloodEventCollector
from src.data.preprocessor import FloodDataPreprocessor
from src.models.model import RandomForestFloodModel, XGBoostFloodModel, get_available_models


def demo_data_collection():
    """Demo: Collect weather data for a single city"""
    print("\n" + "=" * 60)
    print("DEMO 1: DATA COLLECTION")
    print("=" * 60)
    
    collector = MoroccoWeatherDataCollector()
    
    # Collect data for Casablanca for the past 2 years
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365 * 2)
    
    print(f"\nCollecting weather data for Casablanca...")
    print(f"Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
    
    df = collector.fetch_historical_data(
        lat=33.5731,
        lon=-7.5898,
        start_date=start_date.strftime("%Y-%m-%d"),
        end_date=end_date.strftime("%Y-%m-%d"),
        city_name="Casablanca"
    )
    
    if not df.empty:
        print(f"\n✓ Collected {len(df)} hourly records")
        print(f"\nColumns: {list(df.columns)}")
        print(f"\nSample data:")
        print(df.head(3).to_string())
        
        # Create flood labels
        print("\n\nCreating flood risk labels...")
        labeled_df = FloodEventCollector.create_flood_labels(df)
        print(f"\n✓ Created {len(labeled_df)} daily records with flood labels")
        
        # Show label distribution
        print("\nFlood risk distribution:")
        print(labeled_df['flood_risk'].value_counts().sort_index())
        
        return labeled_df
    
    return None


def demo_preprocessing(df):
    """Demo: Preprocess data for ML training"""
    print("\n" + "=" * 60)
    print("DEMO 2: DATA PREPROCESSING")
    print("=" * 60)
    
    preprocessor = FloodDataPreprocessor()
    
    # Engineer features
    print("\nEngineering features...")
    df_engineered = preprocessor.engineer_features(df)
    
    print(f"\n✓ Added {len(df_engineered.columns) - len(df.columns)} new features")
    print(f"New columns: {[c for c in df_engineered.columns if c not in df.columns]}")
    
    # Prepare for tabular models
    print("\nPreparing data for ML training...")
    processed = preprocessor.process_pipeline(df, model_type='tabular')
    
    print(f"\n✓ Data split complete:")
    print(f"  Training samples: {len(processed['X_train'])}")
    print(f"  Validation samples: {len(processed['X_val'])}")
    print(f"  Test samples: {len(processed['X_test'])}")
    
    return processed


def demo_training(processed):
    """Demo: Train ML models"""
    print("\n" + "=" * 60)
    print("DEMO 3: MODEL TRAINING")
    print("=" * 60)
    
    # Check available models
    available = get_available_models()
    print(f"\nAvailable models: {available}")
    
    # Train Random Forest
    print("\n--- Training Random Forest ---")
    rf_model = RandomForestFloodModel(n_estimators=100, max_depth=10)
    rf_history = rf_model.fit(
        processed['X_train'], processed['y_train'],
        processed['X_val'], processed['y_val']
    )
    
    # Evaluate
    test_metrics = rf_model.evaluate(processed['X_test'], processed['y_test'])
    print(f"\n✓ Random Forest Test Results:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model
    rf_model.save_model()
    
    return rf_model


def demo_prediction(model, preprocessor):
    """Demo: Make predictions"""
    print("\n" + "=" * 60)
    print("DEMO 4: FLOOD RISK PREDICTION")
    print("=" * 60)
    
    from predict import FloodRiskPredictor
    
    predictor = FloodRiskPredictor()
    
    # Predict for specific cities
    cities = ['Casablanca', 'Rabat', 'Marrakech', 'Agadir']
    
    print("\nMaking predictions for major cities...")
    print("-" * 60)
    
    for city in cities:
        try:
            result = predictor.predict_for_city(city, days_ahead=1)
            print(f"\n📍 {result['city']} ({result['region']})")
            print(f"   Risk Level: {result['flood_risk_label']}")
            print(f"   Precipitation: {result['weather_conditions']['precipitation_mm']:.1f} mm")
            print(f"   Temperature: {result['weather_conditions']['temperature_c']:.1f}°C")
        except Exception as e:
            print(f"\n📍 {city}: Error - {str(e)}")
    
    print("\n" + "-" * 60)


def main():
    """Run complete demo"""
    print("\n" + "=" * 70)
    print("     MOROCCO FLOOD PREDICTION AI - DEMONSTRATION")
    print("=" * 70)
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # Step 1: Data Collection
        df = demo_data_collection()
        
        if df is not None:
            # Step 2: Preprocessing
            processed = demo_preprocessing(df)
            
            # Step 3: Training
            model = demo_training(processed)
            
            # Step 4: Prediction
            demo_prediction(model, processed.get('preprocessor'))
        
        print("\n" + "=" * 70)
        print("                    DEMO COMPLETED SUCCESSFULLY")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
