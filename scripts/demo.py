#!/usr/bin/env python3
"""
Demo Script

Demonstrates the log analysis and failure prediction capabilities
"""

import sys
import os
import time
import random
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from app.models.log_parser import LogParser
from app.models.anomaly_detector import EnsembleAnomalyDetector
from app.models.failure_predictor import FailurePredictionSystem
from app.data.loghub_downloader import LogHubDownloader


def generate_sample_logs():
    """Generate sample log lines for demonstration"""
    sample_logs = [
        "2024-01-15 10:30:15 INFO [DataNode] Received block report from 192.168.1.100",
        "2024-01-15 10:30:16 INFO [NameNode] Processing block report from DataNode",
        "2024-01-15 10:30:17 WARN [DataNode] Low disk space on /data/disk1",
        "2024-01-15 10:30:18 ERROR [DataNode] Failed to write block blk_123456",
        "2024-01-15 10:30:19 INFO [NameNode] Block blk_123456 marked as corrupted",
        "2024-01-15 10:30:20 INFO [DataNode] Starting block recovery for blk_123456",
        "2024-01-15 10:30:21 ERROR [DataNode] Recovery failed for block blk_123456",
        "2024-01-15 10:30:22 WARN [NameNode] Multiple DataNodes reporting failures",
        "2024-01-15 10:30:23 INFO [DataNode] Attempting to reconnect to NameNode",
        "2024-01-15 10:30:24 ERROR [DataNode] Connection timeout to NameNode",
        "2024-01-15 10:30:25 CRITICAL [System] Multiple critical failures detected",
        "2024-01-15 10:30:26 INFO [DataNode] System shutdown initiated",
        "2024-01-15 10:30:27 ERROR [DataNode] Failed to shutdown gracefully",
        "2024-01-15 10:30:28 CRITICAL [System] Emergency shutdown required",
        "2024-01-15 10:30:29 INFO [DataNode] System shutdown completed"
    ]
    return sample_logs


def demo_log_parsing():
    """Demonstrate log parsing capabilities"""
    print("\n" + "="*60)
    print("DEMO: Log Parsing")
    print("="*60)
    
    # Initialize parser
    parser = LogParser(method="hybrid")
    
    # Sample logs
    sample_logs = generate_sample_logs()
    
    print(f"Parsing {len(sample_logs)} log lines...")
    
    # Parse logs
    templates = parser.parse_logs(sample_logs)
    
    # Display results
    print(f"\nParsing Results:")
    print(f"  Total templates found: {len(templates)}")
    
    # Show unique templates
    unique_templates = set()
    for template in templates:
        if template.template:
            unique_templates.add(template.template)
    
    print(f"  Unique templates: {len(unique_templates)}")
    
    # Show some templates
    print(f"\nSample Templates:")
    for i, template in enumerate(list(unique_templates)[:5]):
        print(f"  {i+1}. {template[:80]}...")
    
    # Show statistics
    stats = parser.get_statistics()
    print(f"\nParsing Statistics:")
    print(f"  Method: {stats['method']}")
    print(f"  Total logs processed: {stats['total_logs']}")
    print(f"  Average template frequency: {stats['avg_template_frequency']:.2f}")
    
    return templates


def demo_anomaly_detection():
    """Demonstrate anomaly detection capabilities"""
    print("\n" + "="*60)
    print("DEMO: Anomaly Detection")
    print("="*60)
    
    # Initialize detector
    detector = EnsembleAnomalyDetector(
        methods=["deeplog", "loganomaly", "isolation_forest"],
        weights=[0.4, 0.3, 0.3]
    )
    
    # Generate sample sequences
    sample_sequences = [
        ["INFO", "INFO", "WARN", "ERROR", "ERROR"],  # Anomalous sequence
        ["INFO", "INFO", "INFO", "INFO", "INFO"],    # Normal sequence
        ["ERROR", "ERROR", "ERROR", "ERROR", "ERROR"], # Very anomalous
        ["INFO", "WARN", "INFO", "WARN", "INFO"],    # Somewhat anomalous
        ["INFO", "INFO", "INFO", "WARN", "INFO"]     # Slightly anomalous
    ]
    
    print(f"Analyzing {len(sample_sequences)} log sequences...")
    
    # Train detector (in real scenario, this would be done on historical data)
    print("Training anomaly detector...")
    detector.fit(sample_sequences)
    
    # Detect anomalies
    is_anomalous, scores = detector.predict(sample_sequences)
    
    # Display results
    print(f"\nAnomaly Detection Results:")
    for i, (sequence, anomalous, score) in enumerate(zip(sample_sequences, is_anomalous, scores)):
        status = "ANOMALOUS" if anomalous else "NORMAL"
        print(f"  Sequence {i+1}: {status} (score: {score:.3f})")
        print(f"    Logs: {' -> '.join(sequence)}")
    
    print(f"\nSummary:")
    print(f"  Anomalies detected: {sum(is_anomalous)}")
    print(f"  Average anomaly score: {np.mean(scores):.3f}")
    
    return is_anomalous, scores


def demo_failure_prediction():
    """Demonstrate failure prediction capabilities"""
    print("\n" + "="*60)
    print("DEMO: Failure Prediction")
    print("="*60)
    
    # Initialize failure predictor
    predictor = FailurePredictionSystem(
        use_early_warning=True,
        use_ml_prediction=True,
        ml_model_type="random_forest"
    )
    
    # Update component health
    predictor.update_component_health("DataNode", 0.3)  # Low health
    predictor.update_component_health("NameNode", 0.7)  # Moderate health
    predictor.update_component_health("Network", 0.2)   # Very low health
    
    # Sample log sequences
    normal_sequence = ["INFO", "INFO", "INFO", "WARN", "INFO"]
    warning_sequence = ["WARN", "ERROR", "WARN", "ERROR", "WARN"]
    critical_sequence = ["ERROR", "ERROR", "CRITICAL", "ERROR", "CRITICAL"]
    
    sequences = [normal_sequence, warning_sequence, critical_sequence]
    
    print("Predicting failures for different log sequences...")
    
    for i, sequence in enumerate(sequences):
        print(f"\nSequence {i+1}: {' -> '.join(sequence)}")
        
        # Predict failure
        prediction = predictor.predict_failure(sequence, anomaly_score=0.1 + i * 0.3)
        
        print(f"  Failure Probability: {prediction.failure_probability:.3f}")
        print(f"  Confidence Score: {prediction.confidence_score:.3f}")
        print(f"  Severity Level: {prediction.severity_level.upper()}")
        print(f"  Recommendations:")
        for rec in prediction.recommendations[:2]:  # Show first 2 recommendations
            print(f"    - {rec}")
    
    # Get system health
    health = predictor.get_system_health()
    print(f"\nSystem Health Overview:")
    print(f"  Overall Health Score: {health.overall_health_score:.3f}")
    print(f"  Failure Risk: {health.failure_risk:.3f}")
    print(f"  Recent Anomalies: {health.recent_anomalies}")
    print(f"  Maintenance Needed: {'Yes' if health.maintenance_needed else 'No'}")
    
    return predictor


def demo_dataset_loading():
    """Demonstrate dataset loading capabilities"""
    print("\n" + "="*60)
    print("DEMO: Dataset Loading")
    print("="*60)
    
    # Initialize downloader
    downloader = LogHubDownloader()
    
    # Show available datasets
    available_datasets = downloader.get_available_datasets()
    print(f"Available datasets: {len(available_datasets)}")
    
    # Show some dataset info
    interesting_datasets = ["hdfs_v1", "openstack", "bgl", "spark"]
    
    for dataset in interesting_datasets:
        if dataset in available_datasets:
            info = downloader.get_dataset_info(dataset)
            print(f"\n{dataset.upper()}:")
            print(f"  Description: {info['description']}")
            print(f"  Size: {info['size']}")
            print(f"  Entries: {info['entries']}")
            print(f"  Anomalies: {info['anomalies']}")
            print(f"  Duration: {info['duration']}")
    
    # Note: Actual download would take time and space
    print(f"\nNote: Dataset downloads are available but not performed in this demo")
    print(f"      Use the API endpoints or scripts to download specific datasets")


def demo_api_integration():
    """Demonstrate API integration capabilities"""
    print("\n" + "="*60)
    print("DEMO: API Integration")
    print("="*60)
    
    print("The system provides a comprehensive REST API with the following endpoints:")
    
    endpoints = [
        ("POST /analyze", "Analyze log lines for anomalies and patterns"),
        ("POST /predict-failure", "Predict system failure based on log sequence"),
        ("GET /system-health", "Get current system health status"),
        ("GET /datasets", "List available datasets"),
        ("POST /datasets/{name}/download", "Download a specific dataset"),
        ("POST /train", "Train ML models on a dataset"),
        ("GET /models", "Get information about trained models"),
        ("POST /models/save", "Save trained models to disk"),
        ("POST /models/load", "Load trained models from disk"),
        ("WebSocket /ws/monitoring", "Real-time monitoring updates")
    ]
    
    for endpoint, description in endpoints:
        print(f"  {endpoint:<30} {description}")
    
    print(f"\nAPI Documentation: http://localhost:8000/docs")
    print(f"Interactive API: http://localhost:8000/redoc")


def run_full_demo():
    """Run the complete demonstration"""
    print("LOG ANALYSIS & FAILURE PREDICTION MVP")
    print("="*60)
    print("This demo showcases the capabilities of the log analysis and")
    print("failure prediction system using LogHub datasets.")
    print("="*60)
    
    try:
        # Run all demos
        templates = demo_log_parsing()
        time.sleep(1)
        
        is_anomalous, scores = demo_anomaly_detection()
        time.sleep(1)
        
        predictor = demo_failure_prediction()
        time.sleep(1)
        
        demo_dataset_loading()
        time.sleep(1)
        
        demo_api_integration()
        
        print("\n" + "="*60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("Next steps:")
        print("1. Start the API server: python -m app.api.main")
        print("2. Train models: python scripts/train_models.py --dataset hdfs_v1")
        print("3. Access the dashboard: http://localhost:8000")
        print("4. Explore the API documentation: http://localhost:8000/docs")
        
    except Exception as e:
        print(f"\nDemo failed: {e}")
        print("Please check your installation and dependencies.")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Log Analysis & Failure Prediction Demo")
    parser.add_argument("--component", "-c", 
                       choices=["parsing", "anomaly", "failure", "datasets", "api", "all"],
                       default="all",
                       help="Component to demo (default: all)")
    
    args = parser.parse_args()
    
    if args.component == "all":
        run_full_demo()
    elif args.component == "parsing":
        demo_log_parsing()
    elif args.component == "anomaly":
        demo_anomaly_detection()
    elif args.component == "failure":
        demo_failure_prediction()
    elif args.component == "datasets":
        demo_dataset_loading()
    elif args.component == "api":
        demo_api_integration()


if __name__ == "__main__":
    main()
