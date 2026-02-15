"""
Configuration loader for Morocco Flood Prediction AI
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, List

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.parent

def load_config() -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def get_api_key(service: str) -> str:
    """Get API key from environment variables"""
    env_var = f"{service.upper()}_API_KEY"
    api_key = os.environ.get(env_var, "")
    if not api_key and service == "openweather":
        print(f"Warning: {env_var} not set. Some features may be limited.")
    return api_key

def get_morocco_cities() -> List[Dict]:
    """Get list of Morocco cities with coordinates"""
    config = load_config()
    return config['morocco']['cities']

def get_flood_risk_zones() -> List[Dict]:
    """Get list of flood risk zones"""
    config = load_config()
    return config['morocco']['flood_risk_zones']

def get_model_config() -> Dict[str, Any]:
    """Get model configuration"""
    config = load_config()
    return config['model']

def get_flood_thresholds() -> Dict[str, float]:
    """Get flood risk thresholds"""
    config = load_config()
    return config['flood_thresholds']

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"

# Ensure directories exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
