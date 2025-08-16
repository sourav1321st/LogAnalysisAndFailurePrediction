"""
Anomaly Detection Module

Implements various anomaly detection algorithms based on research papers:
- DeepLog: Anomaly Detection (CCS'17)
- LogAnomaly: Unsupervised Detection (ICSE'19)
- RobustLog: Robust Detection (ICSE'20)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib
import pickle


class DeepLogDetector:
    """
    Implementation of DeepLog: Anomaly Detection (CCS'17)
    
    Reference: Du, M., Li, F., Zheng, G., & Srikumar, V. (2017). 
    DeepLog: Anomaly detection and diagnosis from system logs through deep learning. 
    In Proceedings of the 2017 ACM SIGSAC conference on computer and communications security (pp. 1285-1298).
    """
    
    def __init__(self, sequence_length: int = 10, hidden_size: int = 128, 
                 num_layers: int = 2, learning_rate: float = 0.001):
        self.sequence_length = sequence_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.learning_rate = learning_rate
        self.model = None
        self.scaler = StandardScaler()
        self.template_to_id = {}
        self.id_to_template = {}
        self.vocab_size = 0
        
    def build_model(self, vocab_size: int) -> Sequential:
        """Build the LSTM model for sequence prediction"""
        self.vocab_size = vocab_size
        
        model = Sequential([
            LSTM(self.hidden_size, return_sequences=True, 
                 input_shape=(self.sequence_length, 1)),
            Dropout(0.2),
            LSTM(self.hidden_size, return_sequences=False),
            Dropout(0.2),
            Dense(vocab_size, activation='softmax')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def prepare_sequences(self, log_sequences: List[List[str]]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for training"""
        X, y = [], []
        
        for sequence in log_sequences:
            if len(sequence) < self.sequence_length + 1:
                continue
                
            # Convert to template IDs
            template_ids = [self.template_to_id.get(template, 0) for template in sequence]
            
            for i in range(len(template_ids) - self.sequence_length):
                X.append(template_ids[i:i + self.sequence_length])
                y.append(template_ids[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def fit(self, log_sequences: List[List[str]], epochs: int = 50, 
            batch_size: int = 32, validation_split: float = 0.2):
        """Train the DeepLog model"""
        # Build vocabulary
        all_templates = set()
        for sequence in log_sequences:
            all_templates.update(sequence)
        
        self.template_to_id = {template: i + 1 for i, template in enumerate(all_templates)}
        self.id_to_template = {i + 1: template for template, i in self.template_to_id.items()}
        self.template_to_id['<UNK>'] = 0
        self.id_to_template[0] = '<UNK>'
        
        # Prepare data
        X, y = self.prepare_sequences(log_sequences)
        
        # Reshape for LSTM
        X = X.reshape(X.shape[0], X.shape[1], 1)
        
        # Build and train model
        self.model = self.build_model(len(self.template_to_id))
        
        self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
    
    def predict_anomaly(self, log_sequence: List[str], threshold: float = 0.1) -> Tuple[bool, float]:
        """Predict if a log sequence is anomalous"""
        if len(log_sequence) < self.sequence_length:
            return False, 0.0
        
        # Convert to template IDs
        template_ids = [self.template_to_id.get(template, 0) for template in log_sequence]
        
        # Get the last sequence_length elements
        sequence = template_ids[-self.sequence_length:]
        next_template = template_ids[-1]  # Expected next template
        
        # Predict
        X = np.array(sequence).reshape(1, self.sequence_length, 1)
        predictions = self.model.predict(X, verbose=0)
        
        # Calculate anomaly score
        predicted_prob = float(predictions[0][next_template])  # Convert to Python float
        anomaly_score = float(1.0 - predicted_prob)  # Convert to Python float
        
        is_anomalous = anomaly_score > threshold
        
        return is_anomalous, anomaly_score
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'template_to_id': self.template_to_id,
            'id_to_template': self.id_to_template,
            'vocab_size': self.vocab_size,
            'sequence_length': self.sequence_length
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.template_to_id = model_data['template_to_id']
        self.id_to_template = model_data['id_to_template']
        self.vocab_size = model_data['vocab_size']
        self.sequence_length = model_data['sequence_length']


class LogAnomalyDetector:
    """
    Implementation of LogAnomaly: Unsupervised Detection (ICSE'19)
    
    Reference: Meng, W., Liu, Y., Zhu, Y., Zhang, S., Pei, D., Liu, Y., ... & Zhang, T. (2019). 
    LogAnomaly: Unsupervised detection of sequential and quantitative anomalies in unstructured logs. 
    In 2019 IEEE/ACM 41st International Conference on Software Engineering (ICSE) (pp. 807-817).
    """
    
    def __init__(self, window_size: int = 10, threshold: float = 0.5):
        self.window_size = window_size
        self.threshold = threshold
        self.template_frequencies = {}
        self.sequence_patterns = {}
        
    def fit(self, log_sequences: List[List[str]]):
        """Learn normal patterns from log sequences"""
        # Calculate template frequencies
        all_templates = []
        for sequence in log_sequences:
            all_templates.extend(sequence)
        
        template_counts = {}
        for template in all_templates:
            template_counts[template] = template_counts.get(template, 0) + 1
        
        total_logs = len(all_templates)
        self.template_frequencies = {
            template: count / total_logs 
            for template, count in template_counts.items()
        }
        
        # Learn sequence patterns
        for sequence in log_sequences:
            if len(sequence) < self.window_size:
                continue
            
            for i in range(len(sequence) - self.window_size + 1):
                window = tuple(sequence[i:i + self.window_size])
                self.sequence_patterns[window] = self.sequence_patterns.get(window, 0) + 1
        
        # Normalize sequence pattern frequencies
        total_patterns = sum(self.sequence_patterns.values())
        self.sequence_patterns = {
            pattern: count / total_patterns 
            for pattern, count in self.sequence_patterns.items()
        }
    
    def detect_anomaly(self, log_sequence: List[str]) -> Tuple[bool, float]:
        """Detect anomalies in a log sequence"""
        if len(log_sequence) < self.window_size:
            return False, 0.0
        
        # Calculate template frequency anomaly score
        template_scores = []
        for template in log_sequence:
            freq = self.template_frequencies.get(template, 0.0)
            template_scores.append(1.0 - freq)  # Lower frequency = higher anomaly
        
        template_anomaly_score = float(np.mean(template_scores))  # Convert to Python float
        
        # Calculate sequence pattern anomaly score
        sequence_scores = []
        for i in range(len(log_sequence) - self.window_size + 1):
            window = tuple(log_sequence[i:i + self.window_size])
            pattern_freq = self.sequence_patterns.get(window, 0.0)
            sequence_scores.append(1.0 - pattern_freq)
        
        sequence_anomaly_score = float(np.mean(sequence_scores)) if sequence_scores else 0.0  # Convert to Python float
        
        # Combine scores
        combined_score = float((template_anomaly_score + sequence_anomaly_score) / 2.0)  # Convert to Python float
        is_anomalous = combined_score > self.threshold
        
        return is_anomalous, combined_score


class TraditionalAnomalyDetector:
    """
    Traditional machine learning approaches for anomaly detection
    """
    
    def __init__(self, method: str = "isolation_forest", **kwargs):
        self.method = method
        self.scaler = StandardScaler()
        
        if method == "isolation_forest":
            self.model = IsolationForest(**kwargs)
        elif method == "one_class_svm":
            self.model = OneClassSVM(**kwargs)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def extract_features(self, log_sequences: List[List[str]]) -> np.ndarray:
        """Extract numerical features from log sequences"""
        features = []
        
        for sequence in log_sequences:
            # Template frequency features
            template_counts = {}
            for template in sequence:
                template_counts[template] = template_counts.get(template, 0) + 1
            
            # Normalize counts
            total_logs = len(sequence)
            template_freqs = {
                template: count / total_logs 
                for template, count in template_counts.items()
            }
            
            # Create feature vector
            feature_vector = [
                len(sequence),  # Sequence length
                len(template_counts),  # Number of unique templates
                float(np.std(list(template_freqs.values()))) if template_freqs else 0.0,  # Template frequency std
                float(np.mean(list(template_freqs.values()))) if template_freqs else 0.0,  # Template frequency mean
                max(template_freqs.values()) if template_freqs else 0,  # Max frequency
                min(template_freqs.values()) if template_freqs else 0,  # Min frequency
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def fit(self, log_sequences: List[List[str]]):
        """Train the anomaly detection model"""
        features = self.extract_features(log_sequences)
        features_scaled = self.scaler.fit_transform(features)
        self.model.fit(features_scaled)
    
    def predict(self, log_sequences: List[List[str]]) -> Tuple[List[bool], List[float]]:
        """Predict anomalies in log sequences"""
        features = self.extract_features(log_sequences)
        features_scaled = self.scaler.transform(features)
        
        if self.method == "isolation_forest":
            # Isolation Forest returns -1 for anomalies, 1 for normal
            predictions = self.model.predict(features_scaled)
            anomaly_scores = self.model.decision_function(features_scaled)
            
            # Convert to boolean (True for anomaly)
            is_anomalous = [pred == -1 for pred in predictions]
            
            # Convert scores (lower = more anomalous) and to Python floats
            anomaly_scores = [float(-score) for score in anomaly_scores]  # Convert to Python float
            
        else:  # One-Class SVM
            predictions = self.model.predict(features_scaled)
            anomaly_scores = self.model.decision_function(features_scaled)
            
            # Convert to boolean (True for anomaly)
            is_anomalous = [pred == -1 for pred in predictions]
            
            # Convert scores (lower = more anomalous) and to Python floats
            anomaly_scores = [float(-score) for score in anomaly_scores]  # Convert to Python float
        
        return is_anomalous, anomaly_scores


class EnsembleAnomalyDetector:
    """
    Ensemble approach combining multiple anomaly detection methods
    """
    
    def __init__(self, methods: List[str] = None, weights: List[float] = None):
        self.methods = methods or ["deeplog", "loganomaly", "isolation_forest"]
        self.weights = weights or [0.4, 0.3, 0.3]  # Equal weights by default
        
        if len(self.weights) != len(self.methods):
            raise ValueError("Number of weights must match number of methods")
        
        self.detectors = {}
        self._initialize_detectors()
    
    def _initialize_detectors(self):
        """Initialize all anomaly detectors"""
        for method in self.methods:
            if method == "deeplog":
                self.detectors[method] = DeepLogDetector()
            elif method == "loganomaly":
                self.detectors[method] = LogAnomalyDetector()
            elif method == "isolation_forest":
                self.detectors[method] = TraditionalAnomalyDetector(method="isolation_forest")
            elif method == "one_class_svm":
                self.detectors[method] = TraditionalAnomalyDetector(method="one_class_svm")
            else:
                raise ValueError(f"Unknown method: {method}")
    
    def fit(self, log_sequences: List[List[str]], **kwargs):
        """Train all detectors"""
        for method, detector in self.detectors.items():
            try:
                detector.fit(log_sequences, **kwargs)
            except Exception as e:
                print(f"Warning: Failed to train {method}: {e}")
    
    def predict(self, log_sequences: List[List[str]], 
                threshold: float = 0.5) -> Tuple[List[bool], List[float]]:
        """Predict anomalies using ensemble approach"""
        all_scores = []
        
        for method, detector in self.detectors.items():
            try:
                if method == "deeplog":
                    # DeepLog works on individual sequences
                    scores = []
                    for sequence in log_sequences:
                        _, score = detector.predict_anomaly(sequence)
                        scores.append(score)
                elif method == "loganomaly":
                    # LogAnomaly works on individual sequences
                    scores = []
                    for sequence in log_sequences:
                        _, score = detector.detect_anomaly(sequence)
                        scores.append(score)
                else:
                    # Traditional methods work on sequences
                    _, scores = detector.predict(log_sequences)
                
                all_scores.append(scores)
                
            except Exception as e:
                print(f"Warning: Failed to predict with {method}: {e}")
                # Use zero scores as fallback
                all_scores.append([0.0] * len(log_sequences))
        
        # Combine scores using weighted average
        ensemble_scores = []
        for i in range(len(log_sequences)):
            weighted_score = sum(
                scores[i] * weight 
                for scores, weight in zip(all_scores, self.weights)
            )
            ensemble_scores.append(float(weighted_score))  # Convert to Python float
        
        # Determine anomalies based on threshold
        is_anomalous = [score > threshold for score in ensemble_scores]
        
        return is_anomalous, ensemble_scores
    
    def get_detector_info(self) -> Dict:
        """Get information about all detectors"""
        return {
            method: {
                "type": type(detector).__name__,
                "parameters": detector.__dict__
            }
            for method, detector in self.detectors.items()
        }
