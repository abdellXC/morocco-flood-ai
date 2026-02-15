"""Morocco Flood Prediction AI - Utilities Module"""
from .config import (
    load_config,
    get_api_key,
    get_morocco_cities,
    get_flood_risk_zones,
    get_model_config,
    get_flood_thresholds,
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODELS_DIR
)

__all__ = [
    'load_config',
    'get_api_key',
    'get_morocco_cities',
    'get_flood_risk_zones',
    'get_model_config',
    'get_flood_thresholds',
    'DATA_DIR',
    'RAW_DATA_DIR',
    'PROCESSED_DATA_DIR',
    'MODELS_DIR'
]
