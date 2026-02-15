"""
Training Pipeline for Morocco Flood Prediction AI
"""
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, get_model_config, MODELS_DIR, PROCESSED_DATA_DIR
from src.data.data_collector import MoroccoWeatherDataCollector, FloodEventCollector
from src.data.preprocessor import FloodDataPreprocessor
from src.models.model import (
    RandomForestFloodModel, XGBoostFloodModel, LSTMFloodModel,
    EnsembleFloodModel, get_available_models
)
from sklearn.metrics import classification_report, confusion_matrix


class FloodPredictionTrainer:
    """Complete training pipeline for flood prediction models"""
    
    def __init__(self, output_dir: Optional[Path] = None):
        self.config = load_config()
        self.output_dir = output_dir or MODELS_DIR
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Initialize components
        self.collector = MoroccoWeatherDataCollector()
        self.preprocessor = FloodDataPreprocessor()
        self.models = {}
        self.results = {}
        
    def collect_data(
        self,
        start_date: str = "2018-01-01",
        end_date: Optional[str] = None,
        force_refresh: bool = False
    ) -> pd.DataFrame:
        """Collect or load weather data"""
        print("\n" + "=" * 60)
        print("STEP 1: DATA COLLECTION")
        print("=" * 60)
        
        # Check for existing data
        existing_files = list(Path('data/raw').glob('morocco_flood_labeled_*.csv'))
        
        if existing_files and not force_refresh:
            latest_file = max(existing_files, key=lambda x: x.stat().st_mtime)
            print(f"Loading existing data from: {latest_file}")
            df = pd.read_csv(latest_file, parse_dates=['datetime'])
            print(f"Loaded {len(df)} records")
            return df
        
        # Collect new data
        print(f"Collecting data from {start_date} to {end_date or 'today'}...")
        df = self.collector.collect_all_historical(
            start_date=start_date,
            end_date=end_date,
            include_flood_zones=True
        )
        
        if df.empty:
            raise ValueError("No data collected!")
        
        # Create labeled dataset
        print("Creating flood risk labels...")
        df = FloodEventCollector.create_flood_labels(df)
        
        # Save data
        from datetime import datetime as dt
        filename = f"morocco_flood_labeled_{start_date.replace('-', '')}_{(end_date or dt.now().strftime('%Y-%m-%d')).replace('-', '')}.csv"
        self.collector.save_data(df, filename)
        
        return df
    
    def preprocess_data(
        self,
        df: pd.DataFrame,
        model_type: str = 'tabular'
    ) -> Dict:
        """Preprocess data for model training"""
        print("\n" + "=" * 60)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 60)
        
        return self.preprocessor.process_pipeline(df, model_type=model_type)
    
    def train_model(
        self,
        model_type: str,
        data: Dict,
        save_model: bool = True
    ) -> Dict:
        """Train a specific model type"""
        print("\n" + "=" * 60)
        print(f"STEP 3: TRAINING {model_type.upper()} MODEL")
        print("=" * 60)
        
        # Extract data
        X_train = data['X_train']
        X_val = data['X_val']
        X_test = data['X_test']
        y_train = data['y_train']
        y_val = data['y_val']
        y_test = data['y_test']
        
        # Initialize model
        if model_type == 'random_forest':
            model = RandomForestFloodModel(n_estimators=200, max_depth=15)
        elif model_type == 'xgboost':
            model = XGBoostFloodModel(n_estimators=200, max_depth=8)
        elif model_type == 'lstm':
            n_features = X_train.shape[-1]
            model = LSTMFloodModel(
                sequence_length=X_train.shape[1] if len(X_train.shape) == 3 else 30,
                n_features=n_features
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train
        history = model.fit(X_train, y_train, X_val, y_val)
        
        # Evaluate on test set
        test_metrics = model.evaluate(X_test, y_test)
        print(f"\nTest Metrics for {model_type}:")
        for metric, value in test_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Generate classification report
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Save model
        if save_model:
            model_filename = f"{model_type}_flood_model_{self.timestamp}"
            model.save_model()
        
        # Store results
        self.models[model_type] = model
        self.results[model_type] = {
            'train_metrics': history.get('train_metrics', {}),
            'val_metrics': history.get('val_metrics', {}),
            'test_metrics': test_metrics,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'y_test': y_test.tolist(),
            'y_pred': y_pred.tolist()
        }
        
        return self.results[model_type]
    
    def train_ensemble(
        self,
        data: Dict,
        model_types: list = ['random_forest', 'xgboost'],
        weights: Optional[list] = None
    ) -> Dict:
        """Train ensemble of models"""
        print("\n" + "=" * 60)
        print("STEP 3b: TRAINING ENSEMBLE MODEL")
        print("=" * 60)
        
        models = []
        
        for model_type in model_types:
            if model_type in self.models:
                models.append(self.models[model_type])
            else:
                # Train model first
                self.train_model(model_type, data, save_model=True)
                models.append(self.models[model_type])
        
        # Create ensemble
        ensemble = EnsembleFloodModel(models, weights)
        
        # Evaluate
        X_test = data['X_test']
        y_test = data['y_test']
        
        test_metrics = ensemble.evaluate(X_test, y_test)
        print(f"\nTest Metrics for Ensemble:")
        for metric, value in test_metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        y_pred = ensemble.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        self.models['ensemble'] = ensemble
        self.results['ensemble'] = {
            'test_metrics': test_metrics,
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'model_types': model_types,
            'weights': weights
        }
        
        return self.results['ensemble']
    
    def save_results(self, filename: Optional[str] = None):
        """Save all results to JSON"""
        if filename is None:
            filename = f"training_results_{self.timestamp}.json"
        
        filepath = self.output_dir / filename
        
        # Convert numpy arrays to lists
        results_json = {}
        for model_type, result in self.results.items():
            results_json[model_type] = {
                k: v for k, v in result.items()
                if k not in ['y_test', 'y_pred']
            }
        
        with open(filepath, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"\nResults saved to: {filepath}")
        
    def plot_confusion_matrix(
        self,
        model_type: str,
        save_plot: bool = True
    ):
        """Plot confusion matrix for a model"""
        if model_type not in self.results:
            print(f"No results for {model_type}")
            return
        
        cm = np.array(self.results[model_type]['confusion_matrix'])
        
        plt.figure(figsize=(10, 8))
        labels = ['No Risk', 'Low', 'Moderate', 'High', 'Extreme']
        
        # Handle case where not all classes are present
        n_classes = cm.shape[0]
        display_labels = labels[:n_classes]
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=display_labels,
            yticklabels=display_labels
        )
        plt.title(f'Confusion Matrix - {model_type.upper()}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_plot:
            filepath = self.output_dir / f"cm_{model_type}_{self.timestamp}.png"
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Confusion matrix saved to: {filepath}")
        
        plt.close()
    
    def plot_feature_importance(
        self,
        feature_names: list,
        save_plot: bool = True
    ):
        """Plot feature importance for tree-based models"""
        if 'random_forest' not in self.models:
            print("Random Forest model not trained")
            return
        
        importance_df = self.models['random_forest'].get_feature_importance(feature_names)
        
        plt.figure(figsize=(12, 8))
        sns.barplot(
            data=importance_df.head(15),
            x='importance', y='feature',
            palette='viridis'
        )
        plt.title('Top 15 Feature Importances - Random Forest')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        
        if save_plot:
            filepath = self.output_dir / f"feature_importance_{self.timestamp}.png"
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Feature importance plot saved to: {filepath}")
        
        plt.close()
        
        return importance_df
    
    def compare_models(self, save_plot: bool = True):
        """Compare all trained models"""
        if not self.results:
            print("No models trained yet")
            return
        
        # Collect metrics
        model_names = []
        metrics_data = {'accuracy': [], 'f1_macro': [], 'precision_macro': [], 'recall_macro': []}
        
        for model_type, result in self.results.items():
            test_metrics = result.get('test_metrics', {})
            model_names.append(model_type.upper())
            for metric in metrics_data.keys():
                metrics_data[metric].append(test_metrics.get(metric, 0))
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for idx, (metric, values) in enumerate(metrics_data.items()):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(model_names, values, color=['#3498db', '#e74c3c', '#2ecc71', '#f39c12'][:len(model_names)])
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_ylim(0, 1)
            ax.set_ylabel('Score')
            
            # Add value labels
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{val:.3f}', ha='center', va='bottom')
        
        plt.suptitle('Model Comparison - Test Metrics', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_plot:
            filepath = self.output_dir / f"model_comparison_{self.timestamp}.png"
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"Model comparison saved to: {filepath}")
        
        plt.close()


def main():
    """Main training script"""
    parser = argparse.ArgumentParser(description='Train Morocco Flood Prediction Models')
    parser.add_argument('--model', type=str, default='all',
                       choices=['random_forest', 'xgboost', 'lstm', 'ensemble', 'all'],
                       help='Model type to train')
    parser.add_argument('--start-date', type=str, default='2018-01-01',
                       help='Start date for data collection (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default=None,
                       help='End date for data collection (YYYY-MM-DD)')
    parser.add_argument('--force-refresh', action='store_true',
                       help='Force refresh data collection')
    parser.add_argument('--save-plots', action='store_true', default=True,
                       help='Save evaluation plots')
    
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("       MOROCCO FLOOD PREDICTION AI - TRAINING PIPELINE")
    print("=" * 70)
    print(f"\nStarted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model type: {args.model}")
    
    # Check available models
    available = get_available_models()
    print(f"\nAvailable models: {available}")
    
    # Initialize trainer
    trainer = FloodPredictionTrainer()
    
    try:
        # Step 1: Collect data
        df = trainer.collect_data(
            start_date=args.start_date,
            end_date=args.end_date,
            force_refresh=args.force_refresh
        )
        
        # Step 2: Preprocess data
        # For tabular models
        tabular_data = trainer.preprocess_data(df, model_type='tabular')
        
        # For sequence models (LSTM)
        if args.model in ['lstm', 'all']:
            sequence_data = trainer.preprocess_data(df, model_type='sequence')
        
        # Step 3: Train models
        if args.model == 'all':
            # Train all available models
            if available['random_forest']:
                trainer.train_model('random_forest', tabular_data)
                trainer.plot_confusion_matrix('random_forest')
            
            if available['xgboost']:
                trainer.train_model('xgboost', tabular_data)
                trainer.plot_confusion_matrix('xgboost')
            
            # Train ensemble
            if available['random_forest'] and available['xgboost']:
                trainer.train_ensemble(tabular_data, ['random_forest', 'xgboost'])
                trainer.plot_confusion_matrix('ensemble')
            
            # Compare models
            trainer.compare_models()
            
        elif args.model == 'lstm':
            trainer.train_model('lstm', sequence_data)
            trainer.plot_confusion_matrix('lstm')
            
        elif args.model == 'ensemble':
            # Train individual models first
            trainer.train_model('random_forest', tabular_data)
            trainer.train_model('xgboost', tabular_data)
            trainer.train_ensemble(tabular_data)
            trainer.compare_models()
            
        else:
            trainer.train_model(args.model, tabular_data)
            trainer.plot_confusion_matrix(args.model)
        
        # Step 4: Save results
        trainer.save_results()
        
        # Step 5: Print summary
        print("\n" + "=" * 70)
        print("                    TRAINING SUMMARY")
        print("=" * 70)
        
        for model_type, result in trainer.results.items():
            test_metrics = result.get('test_metrics', {})
            print(f"\n{model_type.upper()}:")
            print(f"  Accuracy:  {test_metrics.get('accuracy', 0):.4f}")
            print(f"  F1 Score:  {test_metrics.get('f1_macro', 0):.4f}")
            print(f"  Precision: {test_metrics.get('precision_macro', 0):.4f}")
            print(f"  Recall:    {test_metrics.get('recall_macro', 0):.4f}")
        
        print("\n" + "=" * 70)
        print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
