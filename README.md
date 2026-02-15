# Morocco Flood Prediction AI

An AI-powered system for predicting flood risks across Morocco using machine learning and weather data.

## 🎯 Project Overview

This project provides a complete machine learning pipeline for:
- **Data Collection**: Fetches historical and real-time weather data from Open-Meteo API
- **Data Preprocessing**: Feature engineering for flood prediction
- **Model Training**: Multiple ML models (Random Forest, XGBoost, LSTM)
- **Prediction API**: REST API for real-time flood risk predictions

## 🌦️ Flood Risk Levels

| Level | Label | Description |
|-------|-------|-------------|
| 0 | No Risk | Normal conditions |
| 1 | Low Risk | Light precipitation expected |
| 2 | Moderate Risk | Significant precipitation |
| 3 | High Risk | Heavy rain, potential flooding |
| 4 | Extreme Risk | Severe weather, high flood probability |

## 📁 Project Structure

```
morocco-flood-ai/
├── configs/
│   └── config.yaml           # Configuration file
├── data/
│   ├── raw/                  # Raw weather data
│   ├── processed/            # Preprocessed data
│   └── models/               # Trained models
├── src/
│   ├── data/
│   │   ├── data_collector.py # Data collection module
│   │   └── preprocessor.py   # Data preprocessing
│   ├── models/
│   │   └── model.py          # ML model definitions
│   └── utils/
│       └── config.py         # Configuration utilities
├── train.py                  # Training script
├── predict.py                # Prediction module
├── api.py                    # FastAPI web API
├── demo.py                   # Demonstration script
└── requirements.txt          # Python dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd morocco-flood-ai
pip install -r requirements.txt
```

### 2. Collect Data

```python
from src.data.data_collector import MoroccoWeatherDataCollector

collector = MoroccoWeatherDataCollector()
df = collector.collect_all_historical(
    start_date="2020-01-01",
    end_date="2024-01-01",
    include_flood_zones=True
)
```

### 3. Train Model

```bash
# Train all models
python train.py --model all

# Train specific model
python train.py --model random_forest

# Train with custom date range
python train.py --model xgboost --start-date 2019-01-01 --end-date 2024-01-01
```

### 4. Make Predictions

```bash
# Predict for specific city
python predict.py --city Casablanca --days 1

# Predict for all cities
python predict.py --all --days 3
```

### 5. Run API Server

```bash
# Start FastAPI server
uvicorn api:app --reload --port 8000

# Access API documentation
# http://localhost:8000/docs
```

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information |
| `/health` | GET | Health check |
| `/cities` | GET | List all cities |
| `/predict/{city}` | GET | Predict for city |
| `/predict/all` | GET | Predict all cities |
| `/risk/high` | GET | Get high risk areas |
| `/thresholds` | GET | Risk thresholds |
| `/model/info` | GET | Model information |

## 🔧 Configuration

Edit `configs/config.yaml` to customize:

- **Cities**: Add/remove cities for prediction
- **Flood Zones**: Define high-risk areas
- **Model Parameters**: Sequence length, epochs, batch size
- **Flood Thresholds**: Precipitation thresholds for risk levels

## 📈 Features Used for Prediction

- Precipitation (current, 3-day, 7-day, 14-day, 30-day sums)
- Temperature (mean, max, min)
- Relative humidity
- Soil moisture (0-7cm, 7-28cm)
- Wind speed and direction
- Surface pressure
- Seasonal indicators
- Geographic coordinates

## 🧠 Model Architecture

### Random Forest
- Ensemble of decision trees
- Good for tabular data
- Feature importance analysis

### XGBoost
- Gradient boosting
- High accuracy
- Handles missing data

### LSTM (Long Short-Term Memory)
- Deep learning for sequences
- Captures temporal patterns
- Best for time-series data

## 📊 Evaluation Metrics

- **Accuracy**: Overall prediction accuracy
- **Precision**: True positive rate
- **Recall**: Sensitivity to flood events
- **F1 Score**: Balanced metric

## 🌍 Covered Regions in Morocco

- Casablanca-Settat
- Rabat-Salé-Kénitra
- Marrakech-Safi
- Fès-Meknès
- Tanger-Tétouan-Al Hoceïma
- Souss-Massa
- Oriental

## 📝 Example Usage

### Python API

```python
from predict import FloodRiskPredictor

predictor = FloodRiskPredictor(model_type='random_forest')

# Predict for Casablanca
result = predictor.predict_for_city('Casablanca', days_ahead=3)

print(f"Risk Level: {result['flood_risk_label']}")
print(f"Probability: {result['probabilities']}")

# Get high risk areas
high_risk = predictor.get_high_risk_areas(threshold=2)
for area in high_risk:
    print(f"{area['city']}: {area['flood_risk_label']}")
```

### REST API

```bash
# Get prediction for Casablanca
curl "http://localhost:8000/predict/Casablanca?days_ahead=3"

# Get all predictions
curl "http://localhost:8000/predict/all?days_ahead=1"

# Get high risk areas
curl "http://localhost:8000/risk/high?threshold=3"
```

## 📦 Data Sources

- **Open-Meteo API**: Free weather data (no API key required)
- **World Bank Climate Portal**: Historical climate data
- **CHIRPS**: Precipitation data
- **JAXA GSMaP**: Global rainfall data

## 🤝 Contributing

1. Fork the repository
2. Create feature branch
3. Commit changes
4. Push to branch
5. Open Pull Request

## 📄 License

MIT License - See LICENSE file for details

## 📧 Contact

For questions and support, please open an issue on GitHub.

---

**⚠️ Disclaimer**: This system is for educational and research purposes. Always consult official meteorological services for critical weather decisions.
