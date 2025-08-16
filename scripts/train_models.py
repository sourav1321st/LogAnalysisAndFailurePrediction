#!/usr/bin/env python3
"""
Model Training Script

Trains anomaly detection and failure prediction models on LogHub datasets
"""

import sys
import os
import argparse
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.models.log_parser import LogParser
from app.models.anomaly_detector import EnsembleAnomalyDetector, DeepLogDetector
from app.models.failure_predictor import FailurePredictionSystem
from app.data.loghub_downloader import LogHubDownloader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_models(dataset_name: str, model_type: str = "ensemble", 
                output_dir: str = "models", max_samples: int = None):
    """
    Train models on specified dataset
    
    Args:
        dataset_name: Name of the dataset to use
        model_type: Type of model to train ("ensemble", "deeplog", "failure")
        output_dir: Directory to save trained models
        max_samples: Maximum number of samples to use (for testing)
    """
    
    logger.info(f"Starting model training on {dataset_name}")
    start_time = datetime.now()
    
    # Initialize components
    downloader = LogHubDownloader()
    log_parser = LogParser(method="hybrid")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    try:
        # Load dataset
        logger.info(f"Loading dataset: {dataset_name}")
        
        if dataset_name.startswith("hdfs"):
            version = dataset_name.split("_")[1]
            log_df, labels_df = downloader.load_hdfs_dataset(version)
        elif dataset_name == "openstack":
            log_df, labels_df = downloader.load_openstack_dataset()
        elif dataset_name == "bgl":
            # Load BGL dataset
            filepath = downloader.download_dataset('bgl')
            extract_dir = downloader.extract_dataset(filepath)
            log_df, labels_df = downloader._load_hdfs_v1(extract_dir)  # Reuse method
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        logger.info(f"Loaded {len(log_df)} log entries")
        
        # Limit samples if specified
        if max_samples and len(log_df) > max_samples:
            log_df = log_df.sample(n=max_samples, random_state=42)
            logger.info(f"Limited to {max_samples} samples")
        
        # Parse logs
        logger.info("Parsing logs...")
        log_lines = log_df['content'].tolist()
        templates = log_parser.parse_logs(log_lines)
        
        # Extract template sequences
        template_sequences = []
        for template in templates:
            if template.template:
                template_sequences.append(template.template)
        
        logger.info(f"Extracted {len(template_sequences)} unique templates")
        
        # Train models based on type
        if model_type == "ensemble":
            train_ensemble_model(template_sequences, output_path, dataset_name)
        elif model_type == "deeplog":
            train_deeplog_model(template_sequences, output_path, dataset_name)
        elif model_type == "failure":
            train_failure_model(template_sequences, labels_df, output_path, dataset_name)
        elif model_type == "all":
            train_ensemble_model(template_sequences, output_path, dataset_name)
            train_deeplog_model(template_sequences, output_path, dataset_name)
            train_failure_model(template_sequences, labels_df, output_path, dataset_name)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Save parsing statistics
        parsing_stats = log_parser.get_statistics()
        with open(output_path / f"{dataset_name}_parsing_stats.json", 'w') as f:
            import json
            json.dump(parsing_stats, f, indent=2, default=str)
        
        training_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Save training summary
        summary = {
            "dataset": dataset_name,
            "model_type": model_type,
            "training_time": training_time,
            "samples_processed": len(log_df),
            "templates_found": len(template_sequences),
            "timestamp": datetime.now().isoformat()
        }
        
        with open(output_path / f"{dataset_name}_training_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


def train_ensemble_model(template_sequences: list, output_path: Path, dataset_name: str):
    """Train ensemble anomaly detection model"""
    logger.info("Training ensemble anomaly detection model...")
    
    # Create sequences for training
    sequences = []
    for i in range(0, len(template_sequences), 10):  # Create sequences of 10 templates
        sequence = template_sequences[i:i+10]
        if len(sequence) >= 5:  # Minimum sequence length
            sequences.append(sequence)
    
    logger.info(f"Created {len(sequences)} sequences for training")
    
    # Initialize and train ensemble detector
    ensemble_detector = EnsembleAnomalyDetector(
        methods=["deeplog", "loganomaly", "isolation_forest"],
        weights=[0.4, 0.3, 0.3]
    )
    
    ensemble_detector.fit(sequences)
    
    # Save model
    model_path = output_path / f"{dataset_name}_ensemble_detector.pkl"
    joblib.dump(ensemble_detector, model_path)
    logger.info(f"Saved ensemble model to {model_path}")
    
    # Test model
    test_sequences = sequences[:min(10, len(sequences))]
    is_anomalous, scores = ensemble_detector.predict(test_sequences)
    logger.info(f"Test results: {sum(is_anomalous)} anomalies detected")


def train_deeplog_model(template_sequences: list, output_path: Path, dataset_name: str):
    """Train DeepLog model"""
    logger.info("Training DeepLog model...")
    
    # Create sequences for DeepLog
    sequences = []
    for i in range(0, len(template_sequences), 10):
        sequence = template_sequences[i:i+10]
        if len(sequence) >= 5:
            sequences.append(sequence)
    
    # Initialize and train DeepLog
    deeplog_detector = DeepLogDetector(
        sequence_length=10,
        hidden_size=128,
        learning_rate=0.001
    )
    
    try:
        deeplog_detector.fit(sequences, epochs=20, batch_size=32)
        
        # Save model
        model_path = output_path / f"{dataset_name}_deeplog_detector.pkl"
        deeplog_detector.save_model(str(model_path))
        logger.info(f"Saved DeepLog model to {model_path}")
        
    except Exception as e:
        logger.warning(f"DeepLog training failed: {e}")


def train_failure_model(template_sequences: list, labels_df: pd.DataFrame, 
                       output_path: Path, dataset_name: str):
    """Train failure prediction model"""
    logger.info("Training failure prediction model...")
    
    # Create sequences for failure prediction
    sequences = []
    for i in range(0, len(template_sequences), 10):
        sequence = template_sequences[i:i+10]
        if len(sequence) >= 5:
            sequences.append(sequence)
    
    # Create synthetic failure labels if not available
    if labels_df is None:
        # Create synthetic labels based on sequence characteristics
        failure_labels = []
        for sequence in sequences:
            # Simple heuristic: sequences with many unique templates might indicate issues
            unique_ratio = len(set(sequence)) / len(sequence)
            failure_labels.append(1 if unique_ratio > 0.8 else 0)
    else:
        # Use actual labels (would need to be adapted based on label format)
        failure_labels = [0] * len(sequences)  # Placeholder
    
    # Initialize and train failure predictor
    failure_predictor = FailurePredictionSystem(
        use_early_warning=True,
        use_ml_prediction=True,
        ml_model_type="random_forest"
    )
    
    # Create timestamps for training
    timestamps = [datetime.now() + timedelta(hours=i) for i in range(len(sequences))]
    
    # Create synthetic anomaly scores
    anomaly_scores = [0.1 + 0.8 * np.random.random() for _ in sequences]
    
    try:
        failure_predictor.ml_predictor.fit(
            sequences, anomaly_scores, timestamps, failure_labels
        )
        
        # Save model
        model_path = output_path / f"{dataset_name}_failure_predictor.pkl"
        failure_predictor.ml_predictor.save_model(str(model_path))
        logger.info(f"Saved failure predictor to {model_path}")
        
    except Exception as e:
        logger.warning(f"Failure prediction training failed: {e}")


def evaluate_models(dataset_name: str, models_dir: str = "models"):
    """Evaluate trained models"""
    logger.info(f"Evaluating models for {dataset_name}")
    
    models_path = Path(models_dir)
    
    # Load test data
    downloader = LogHubDownloader()
    
    if dataset_name.startswith("hdfs"):
        version = dataset_name.split("_")[1]
        log_df, labels_df = downloader.load_hdfs_dataset(version)
    else:
        raise ValueError(f"Evaluation not implemented for {dataset_name}")
    
    # Use a subset for evaluation
    test_df = log_df.sample(n=min(1000, len(log_df)), random_state=42)
    
    # Parse test logs
    log_parser = LogParser(method="hybrid")
    templates = log_parser.parse_logs(test_df['content'].tolist())
    
    template_sequences = []
    for template in templates:
        if template.template:
            template_sequences.append(template.template)
    
    # Create test sequences
    test_sequences = []
    for i in range(0, len(template_sequences), 10):
        sequence = template_sequences[i:i+10]
        if len(sequence) >= 5:
            test_sequences.append(sequence)
    
    # Evaluate ensemble model
    ensemble_path = models_path / f"{dataset_name}_ensemble_detector.pkl"
    if ensemble_path.exists():
        ensemble_detector = joblib.load(ensemble_path)
        is_anomalous, scores = ensemble_detector.predict(test_sequences)
        
        logger.info(f"Ensemble model results:")
        logger.info(f"  Anomalies detected: {sum(is_anomalous)}")
        logger.info(f"  Average score: {np.mean(scores):.3f}")
    
    # Evaluate DeepLog model
    deeplog_path = models_path / f"{dataset_name}_deeplog_detector.pkl"
    if deeplog_path.exists():
        deeplog_detector = DeepLogDetector()
        deeplog_detector.load_model(str(deeplog_path))
        
        deeplog_scores = []
        for sequence in test_sequences:
            _, score = deeplog_detector.predict_anomaly(sequence)
            deeplog_scores.append(score)
        
        logger.info(f"DeepLog model results:")
        logger.info(f"  Average score: {np.mean(deeplog_scores):.3f}")


def main():
    parser = argparse.ArgumentParser(description="Train ML models on LogHub datasets")
    parser.add_argument("--dataset", "-d", default="hdfs_v1", 
                       help="Dataset to use (default: hdfs_v1)")
    parser.add_argument("--model-type", "-m", default="ensemble",
                       choices=["ensemble", "deeplog", "failure", "all"],
                       help="Type of model to train (default: ensemble)")
    parser.add_argument("--output-dir", "-o", default="models",
                       help="Output directory for models (default: models)")
    parser.add_argument("--max-samples", "-s", type=int,
                       help="Maximum number of samples to use (for testing)")
    parser.add_argument("--evaluate", "-e", action="store_true",
                       help="Evaluate trained models")
    
    args = parser.parse_args()
    
    try:
        # Train models
        train_models(
            dataset_name=args.dataset,
            model_type=args.model_type,
            output_dir=args.output_dir,
            max_samples=args.max_samples
        )
        
        # Evaluate if requested
        if args.evaluate:
            evaluate_models(args.dataset, args.output_dir)
        
    except Exception as e:
        logger.error(f"Script failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
