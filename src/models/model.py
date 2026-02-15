"""
Machine Learning Models for Morocco Flood Prediction
Includes LSTM, Random Forest, XGBoost, and Ensemble models
"""
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List, Any
from pathlib import Path
import joblib
import json
from datetime import datetime
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.config import load_config, get_model_config, MODELS_DIR

# ML Libraries
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

# Try importing deep learning libraries
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        LSTM, Dense, Dropout, BatchNormalization,
        Input, concatenate, Bidirectional
    )
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.utils import to_categorical
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. LSTM models will be disabled.")

# Try importing XGBoost and LightGBM
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class FloodRiskClassifier:
    """Base class for flood risk classification"""
    
    def __init__(self, model_name: str = "flood_classifier"):
        self.model_name = model_name
        self.model = None
        self.history = None
        self.config = load_config()
        self.model_config = get_model_config()
        
    def save_model(self, filepath: Optional[Path] = None):
        """Save model to file"""
        raise NotImplementedError
        
    def load_model(self, filepath: Optional[Path] = None):
        """Load model from file"""
        raise NotImplementedError
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        raise NotImplementedError
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities"""
        raise NotImplementedError
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance"""
        y_pred = self.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision_macro': precision_score(y, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y, y_pred, average='macro', zero_division=0)
        }
        
        return metrics


class RandomForestFloodModel(FloodRiskClassifier):
    """Random Forest classifier for flood prediction"""
    
    def __init__(self, n_estimators: int = 200, max_depth: int = 15, **kwargs):
        super().__init__(model_name="random_forest")
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.model_config['training']['random_state'],
            n_jobs=-1,
            class_weight='balanced',
            **kwargs
        )
        
    def fit(self, X: np.ndarray, y: np.ndarray, 
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict:
        """
        Train the Random Forest model
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (used for OOB score)
            y_val: Validation labels
            
        Returns:
            Training history dictionary
        """
        print(f"Training Random Forest with {X.shape[0]} samples...")
        
        self.model.fit(X, y)
        
        # Calculate training metrics
        train_metrics = self.evaluate(X, y)
        
        # Calculate validation metrics if provided
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val)
        
        self.history = {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'oob_score': self.model.oob_score_ if hasattr(self.model, 'oob_score_') else None
        }
        
        print(f"Training complete. Train F1: {train_metrics['f1_macro']:.4f}")
        if val_metrics:
            print(f"Validation F1: {val_metrics['f1_macro']:.4f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
    
    def save_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.pkl"
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")
        
    def load_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.pkl"
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, feature_names: List[str]) -> pd.DataFrame:
        """Get feature importance"""
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance_df


class XGBoostFloodModel(FloodRiskClassifier):
    """XGBoost classifier for flood prediction"""
    
    def __init__(self, n_estimators: int = 200, max_depth: int = 8, **kwargs):
        super().__init__(model_name="xgboost")
        
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed")
        
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.model_config['training']['random_state'],
            use_label_encoder=False,
            eval_metric='mlogloss',
            **kwargs
        )
        
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict:
        """Train the XGBoost model"""
        print(f"Training XGBoost with {X.shape[0]} samples...")
        
        eval_set = [(X, y)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=True
        )
        
        train_metrics = self.evaluate(X, y)
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val)
        
        self.history = {
            'train_metrics': train_metrics,
            'val_metrics': val_metrics
        }
        
        print(f"Training complete. Train F1: {train_metrics['f1_macro']:.4f}")
        if val_metrics:
            print(f"Validation F1: {val_metrics['f1_macro']:.4f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
    
    def save_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.json"
        self.model.save_model(filepath)
        print(f"Model saved to {filepath}")
        
    def load_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.json"
        self.model.load_model(filepath)
        print(f"Model loaded from {filepath}")


class LSTMFloodModel(FloodRiskClassifier):
    """LSTM model for sequence-based flood prediction"""
    
    def __init__(self, sequence_length: int = 30, n_features: int = 18, 
                 n_classes: int = 5, **kwargs):
        super().__init__(model_name="lstm")
        
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is not installed")
        
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.n_classes = n_classes
        self.training_config = get_model_config()['training']
        
        self.model = self._build_model()
        
    def _build_model(self) -> Sequential:
        """Build LSTM model architecture"""
        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, input_shape=(self.sequence_length, self.n_features)),
            BatchNormalization(),
            Dropout(0.3),
            
            # Second LSTM layer
            LSTM(64, return_sequences=True),
            BatchNormalization(),
            Dropout(0.3),
            
            # Third LSTM layer
            LSTM(32, return_sequences=False),
            BatchNormalization(),
            Dropout(0.2),
            
            # Dense layers
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            Dense(32, activation='relu'),
            
            # Output layer
            Dense(self.n_classes, activation='softmax')
        ])
        
        optimizer = Adam(learning_rate=self.training_config['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict:
        """Train the LSTM model"""
        print(f"Training LSTM with {X.shape[0]} samples...")
        print(f"Input shape: {X.shape}")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=self.training_config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        # Train
        history = self.model.fit(
            X, y,
            epochs=self.training_config['epochs'],
            batch_size=self.training_config['batch_size'],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        
        self.history = history.history
        
        # Calculate final metrics
        train_metrics = self.evaluate(X, y)
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_metrics = self.evaluate(X_val, y_val)
        
        self.history['train_metrics'] = train_metrics
        self.history['val_metrics'] = val_metrics
        
        print(f"Training complete. Train F1: {train_metrics['f1_macro']:.4f}")
        if val_metrics:
            print(f"Validation F1: {val_metrics['f1_macro']:.4f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.model.predict(X, verbose=0)
        return np.argmax(proba, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0)
    
    def save_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.keras"
        self.model.save_weights(filepath)
        
        # Save model config
        config = {
            'sequence_length': self.sequence_length,
            'n_features': self.n_features,
            'n_classes': self.n_classes
        }
        with open(MODELS_DIR / f"{self.model_name}_config.json", 'w') as f:
            json.dump(config, f)
        
        print(f"Model saved to {filepath}")
        
    def load_model(self, filepath: Optional[Path] = None):
        if filepath is None:
            filepath = MODELS_DIR / f"{self.model_name}_model.keras"
        
        # Load config
        with open(MODELS_DIR / f"{self.model_name}_config.json", 'r') as f:
            config = json.load(f)
        
        self.sequence_length = config['sequence_length']
        self.n_features = config['n_features']
        self.n_classes = config['n_classes']
        
        self.model = self._build_model()
        self.model.load_weights(filepath)
        print(f"Model loaded from {filepath}")


class EnsembleFloodModel(FloodRiskClassifier):
    """Ensemble of multiple models for improved predictions"""
    
    def __init__(self, models: List[FloodRiskClassifier], weights: Optional[List[float]] = None):
        super().__init__(model_name="ensemble")
        self.models = models
        self.weights = weights if weights else [1.0] * len(models)
        
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict:
        """Train all models in the ensemble"""
        all_histories = {}
        
        for i, model in enumerate(self.models):
            print(f"\n--- Training Model {i+1}/{len(self.models)}: {model.model_name} ---")
            history = model.fit(X, y, X_val, y_val)
            all_histories[f'model_{i}_{model.model_name}'] = history
        
        self.history = all_histories
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Weighted voting for predictions"""
        predictions = []
        
        for model, weight in zip(self.models, self.weights):
            proba = model.predict_proba(X)
            predictions.append(proba * weight)
        
        # Average probabilities
        avg_proba = np.mean(predictions, axis=0)
        return np.argmax(avg_proba, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Average probabilities from all models"""
        predictions = []
        
        for model, weight in zip(self.models, self.weights):
            proba = model.predict_proba(X)
            predictions.append(proba * weight)
        
        return np.mean(predictions, axis=0)
    
    def save_model(self, filepath: Optional[Path] = None):
        for i, model in enumerate(self.models):
            model.save_model(MODELS_DIR / f"ensemble_model_{i}_{model.model_name}")
        print("All ensemble models saved")
        
    def load_model(self, filepath: Optional[Path] = None):
        for i, model in enumerate(self.models):
            model.load_model(MODELS_DIR / f"ensemble_model_{i}_{model.model_name}")
        print("All ensemble models loaded")


def get_available_models() -> Dict[str, bool]:
    """Check which model types are available"""
    return {
        'random_forest': True,
        'xgboost': XGBOOST_AVAILABLE,
        'lightgbm': LIGHTGBM_AVAILABLE,
        'lstm': TF_AVAILABLE,
        'ensemble': True
    }


if __name__ == "__main__":
    print("Available models:", get_available_models())
