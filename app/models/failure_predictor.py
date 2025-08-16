"""
Failure Prediction Module

Combines anomaly detection with failure prediction capabilities based on:
- Early Warning Systems (DSN'18)
- Proactive Failure Management (ICSE'19)
- Predicting Node Failures (HPDC'16)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
import joblib
import warnings
warnings.filterwarnings('ignore')


@dataclass
class FailurePrediction:
    """Represents a failure prediction result"""
    timestamp: datetime
    failure_probability: float
    confidence_score: float
    time_to_failure: Optional[timedelta]
    failure_type: Optional[str]
    severity_level: str  # 'low', 'medium', 'high', 'critical'
    contributing_factors: List[str]
    recommendations: List[str]


@dataclass
class SystemHealth:
    """Represents system health status"""
    timestamp: datetime
    overall_health_score: float
    component_health: Dict[str, float]
    recent_anomalies: int
    failure_risk: float
    maintenance_needed: bool


class EarlyWarningSystem:
    """
    Implementation of Early Warning Systems for failure prediction
    
    Reference: Various papers on early warning systems in distributed systems
    """
    
    def __init__(self, warning_threshold: float = 0.3, 
                 critical_threshold: float = 0.7,
                 prediction_horizon: int = 24):  # hours
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.prediction_horizon = prediction_horizon
        self.anomaly_history = []
        self.failure_history = []
        self.health_trends = {}
        
    def update_anomaly_history(self, anomaly_score: float, timestamp: datetime):
        """Update anomaly history for trend analysis"""
        self.anomaly_history.append({
            'timestamp': timestamp,
            'score': anomaly_score
        })
        
        # Keep only recent history (last 7 days)
        cutoff_time = timestamp - timedelta(days=7)
        self.anomaly_history = [
            entry for entry in self.anomaly_history 
            if entry['timestamp'] > cutoff_time
        ]
    
    def calculate_health_trend(self, component: str) -> float:
        """Calculate health trend for a component"""
        if component not in self.health_trends:
            return 1.0
        
        recent_scores = self.health_trends[component][-10:]  # Last 10 scores
        if len(recent_scores) < 2:
            return 1.0
        
        # Calculate trend (negative slope indicates degradation)
        x = np.arange(len(recent_scores))
        slope = np.polyfit(x, recent_scores, 1)[0]
        
        # Normalize slope to [0, 1] range
        trend_score = max(0, 1 + slope)
        return trend_score
    
    def predict_failure_risk(self, current_anomaly_score: float, 
                           component_health: Dict[str, float]) -> FailurePrediction:
        """Predict failure risk based on current state"""
        timestamp = datetime.now()
        
        # Update anomaly history
        self.update_anomaly_history(current_anomaly_score, timestamp)
        
        # Calculate trend-based risk
        trend_risk = 0.0
        if len(self.anomaly_history) >= 5:
            recent_scores = [entry['score'] for entry in self.anomaly_history[-5:]]
            trend_risk = np.mean(recent_scores) * 0.6 + np.std(recent_scores) * 0.4
        
        # Calculate component health risk
        component_risk = 0.0
        contributing_factors = []
        
        for component, health in component_health.items():
            trend = self.calculate_health_trend(component)
            if health < 0.5:
                component_risk += (1 - health) * 0.3
                contributing_factors.append(f"Low health in {component}")
            if trend < 0.8:
                component_risk += (1 - trend) * 0.2
                contributing_factors.append(f"Degrading trend in {component}")
        
        # Combine risks
        total_risk = (current_anomaly_score * 0.4 + 
                     trend_risk * 0.3 + 
                     component_risk * 0.3)
        
        # Determine severity level
        if total_risk >= self.critical_threshold:
            severity = 'critical'
        elif total_risk >= self.warning_threshold:
            severity = 'high'
        elif total_risk >= self.warning_threshold * 0.5:
            severity = 'medium'
        else:
            severity = 'low'
        
        # Calculate confidence based on data quality
        confidence = min(1.0, len(self.anomaly_history) / 50.0)
        
        # Estimate time to failure
        time_to_failure = None
        if total_risk > 0.5:
            # Rough estimation based on risk level
            hours_to_failure = int(self.prediction_horizon * (1 - total_risk))
            time_to_failure = timedelta(hours=hours_to_failure)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(total_risk, contributing_factors)
        
        return FailurePrediction(
            timestamp=timestamp,
            failure_probability=total_risk,
            confidence_score=confidence,
            time_to_failure=time_to_failure,
            failure_type=None,  # Would need more specific data
            severity_level=severity,
            contributing_factors=contributing_factors,
            recommendations=recommendations
        )
    
    def _generate_recommendations(self, risk: float, factors: List[str]) -> List[str]:
        """Generate recommendations based on risk level and factors"""
        recommendations = []
        
        if risk > 0.7:
            recommendations.append("Immediate system inspection required")
            recommendations.append("Consider system shutdown for maintenance")
        elif risk > 0.5:
            recommendations.append("Schedule maintenance within 24 hours")
            recommendations.append("Monitor system closely")
        elif risk > 0.3:
            recommendations.append("Plan maintenance within 48 hours")
            recommendations.append("Review system logs for patterns")
        
        if "Low health" in str(factors):
            recommendations.append("Check component health metrics")
        
        if "Degrading trend" in str(factors):
            recommendations.append("Investigate performance degradation")
        
        return recommendations


class MLFailurePredictor:
    """
    Machine Learning-based failure prediction using various algorithms
    """
    
    def __init__(self, model_type: str = "random_forest", 
                 sequence_length: int = 20):
        self.model_type = model_type
        self.sequence_length = sequence_length
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def _create_ml_model(self, input_dim: int) -> Union[RandomForestClassifier, 
                                                       GradientBoostingClassifier,
                                                       LogisticRegression]:
        """Create ML model based on type"""
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif self.model_type == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        elif self.model_type == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _create_lstm_model(self, input_shape: Tuple[int, int]) -> Sequential:
        """Create LSTM model for sequence prediction"""
        model = Sequential([
            Bidirectional(LSTM(64, return_sequences=True), input_shape=input_shape),
            Dropout(0.2),
            Bidirectional(LSTM(32, return_sequences=False)),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def extract_features(self, log_sequences: List[List[str]], 
                        anomaly_scores: List[float],
                        timestamps: List[datetime]) -> np.ndarray:
        """Extract comprehensive features for failure prediction"""
        features = []
        
        for i, (sequence, anomaly_score, timestamp) in enumerate(
            zip(log_sequences, anomaly_scores, timestamps)):
            
            # Basic sequence features
            sequence_length = len(sequence)
            unique_templates = len(set(sequence))
            template_diversity = unique_templates / sequence_length if sequence_length > 0 else 0
            
            # Template frequency features
            template_counts = {}
            for template in sequence:
                template_counts[template] = template_counts.get(template, 0) + 1
            
            template_freqs = list(template_counts.values())
            max_freq = max(template_freqs) if template_freqs else 0
            min_freq = min(template_freqs) if template_freqs else 0
            freq_std = float(np.std(template_freqs)) if len(template_freqs) > 1 else 0.0  # Convert to Python float
            
            # Temporal features
            hour = timestamp.hour
            day_of_week = timestamp.weekday()
            is_weekend = 1 if day_of_week >= 5 else 0
            
            # Anomaly-related features
            recent_anomalies = 0
            if i >= 10:
                recent_anomalies = sum(1 for score in anomaly_scores[i-10:i] if score > 0.5)
            
            # Create feature vector
            feature_vector = [
                sequence_length,
                unique_templates,
                template_diversity,
                max_freq,
                min_freq,
                freq_std,
                anomaly_score,
                recent_anomalies,
                hour,
                day_of_week,
                is_weekend
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def prepare_sequences(self, log_sequences: List[List[str]], 
                         anomaly_scores: List[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare sequences for LSTM model"""
        X, y = [], []
        
        for i in range(len(log_sequences) - self.sequence_length):
            # Create sequence of features
            sequence_features = []
            for j in range(i, i + self.sequence_length):
                if j < len(log_sequences):
                    # Simplified features for LSTM
                    seq_len = len(log_sequences[j])
                    unique_templates = len(set(log_sequences[j]))
                    anomaly_score = anomaly_scores[j] if j < len(anomaly_scores) else 0
                    
                    sequence_features.append([seq_len, unique_templates, anomaly_score])
            
            if len(sequence_features) == self.sequence_length:
                X.append(sequence_features)
                # Use next anomaly score as target (simplified)
                next_anomaly = anomaly_scores[i + self.sequence_length] if i + self.sequence_length < len(anomaly_scores) else 0
                y.append(1 if next_anomaly > 0.5 else 0)
        
        return np.array(X), np.array(y)
    
    def fit(self, log_sequences: List[List[str]], 
            anomaly_scores: List[float],
            timestamps: List[datetime],
            failure_labels: List[int] = None):
        """Train the failure prediction model"""
        
        if self.model_type == "lstm":
            # LSTM model
            X, y = self.prepare_sequences(log_sequences, anomaly_scores)
            if len(X) == 0:
                raise ValueError("Insufficient data for LSTM training")
            
            self.model = self._create_lstm_model((X.shape[1], X.shape[2]))
            self.model.fit(X, y, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
            
        else:
            # Traditional ML model
            features = self.extract_features(log_sequences, anomaly_scores, timestamps)
            
            if failure_labels is None:
                # Create synthetic labels based on anomaly scores
                failure_labels = [1 if score > 0.7 else 0 for score in anomaly_scores]
            
            # Ensure we have the same number of features and labels
            min_length = min(len(features), len(failure_labels))
            features = features[:min_length]
            failure_labels = failure_labels[:min_length]
            
            # Scale features
            features_scaled = self.scaler.fit_transform(features)
            
            # Create and train model
            self.model = self._create_ml_model(features.shape[1])
            self.model.fit(features_scaled, failure_labels)
            
            # Store feature names for interpretability
            self.feature_names = [
                'sequence_length', 'unique_templates', 'template_diversity',
                'max_freq', 'min_freq', 'freq_std', 'anomaly_score',
                'recent_anomalies', 'hour', 'day_of_week', 'is_weekend'
            ]
    
    def predict_failure_probability(self, log_sequence: List[str],
                                  anomaly_score: float,
                                  timestamp: datetime) -> float:
        """Predict failure probability for a single sequence"""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        if self.model_type == "lstm":
            # For LSTM, we need a sequence of features
            # This is a simplified version - in practice, you'd need more context
            return float(anomaly_score)  # Convert to Python float
        
        else:
            # Traditional ML model
            features = self.extract_features([log_sequence], [anomaly_score], [timestamp])
            features_scaled = self.scaler.transform(features)
            
            if hasattr(self.model, 'predict_proba'):
                probability = float(self.model.predict_proba(features_scaled)[0][1])  # Convert to Python float
            else:
                # For models without predict_proba, use decision function
                decision = float(self.model.decision_function(features_scaled)[0])  # Convert to Python float
                probability = float(1 / (1 + np.exp(-decision)))  # Convert to Python float
            
            return probability
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance (for tree-based models)"""
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        
        # Convert numpy values to Python native types
        importance_dict = {}
        for name, importance in zip(self.feature_names, self.model.feature_importances_):
            importance_dict[name] = float(importance)  # Convert numpy.float64 to Python float
        
        return importance_dict
    
    def save_model(self, filepath: str):
        """Save the trained model"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_type': self.model_type,
            'sequence_length': self.sequence_length
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath: str):
        """Load a trained model"""
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_names = model_data['feature_names']
        self.model_type = model_data['model_type']
        self.sequence_length = model_data['sequence_length']


class FailurePredictionSystem:
    """
    Main failure prediction system that combines early warning and ML approaches
    """
    
    def __init__(self, use_early_warning: bool = True, 
                 use_ml_prediction: bool = True,
                 ml_model_type: str = "random_forest"):
        self.use_early_warning = use_early_warning
        self.use_ml_prediction = use_ml_prediction
        
        if use_early_warning:
            self.early_warning = EarlyWarningSystem()
        
        if use_ml_prediction:
            self.ml_predictor = MLFailurePredictor(model_type=ml_model_type)
        
        self.component_health = {}
        self.prediction_history = []
        
    def update_component_health(self, component: str, health_score: float):
        """Update health score for a component"""
        if component not in self.component_health:
            self.component_health[component] = []
        
        self.component_health[component].append(health_score)
        
        # Keep only recent health scores
        if len(self.component_health[component]) > 100:
            self.component_health[component] = self.component_health[component][-100:]
    
    def predict_failure(self, log_sequence: List[str],
                       anomaly_score: float,
                       timestamp: datetime = None) -> FailurePrediction:
        """Predict failure using combined approach"""
        if timestamp is None:
            timestamp = datetime.now()
        
        # Get component health scores
        component_health = {}
        for component, health_scores in self.component_health.items():
            if health_scores:
                component_health[component] = health_scores[-1]
        
        # Combine predictions from different methods
        predictions = []
        weights = []
        
        if self.use_early_warning:
            early_warning_pred = self.early_warning.predict_failure_risk(
                anomaly_score, component_health
            )
            predictions.append(early_warning_pred.failure_probability)
            weights.append(0.6)  # Higher weight for early warning
        
        if self.use_ml_prediction:
            try:
                ml_prob = self.ml_predictor.predict_failure_probability(
                    log_sequence, anomaly_score, timestamp
                )
                predictions.append(ml_prob)
                weights.append(0.4)
            except Exception as e:
                print(f"ML prediction failed: {e}")
                # Fallback to early warning only
                if not predictions:
                    early_warning_pred = self.early_warning.predict_failure_risk(
                        anomaly_score, component_health
                    )
                    predictions.append(early_warning_pred.failure_probability)
                    weights.append(1.0)
        
        # Calculate weighted average
        if predictions:
            total_probability = sum(p * w for p, w in zip(predictions, weights))
            total_weight = sum(weights)
            final_probability = float(total_probability / total_weight)  # Convert to Python float
        else:
            final_probability = float(anomaly_score)  # Convert to Python float
        
        # Create final prediction
        prediction = FailurePrediction(
            timestamp=timestamp,
            failure_probability=final_probability,
            confidence_score=0.8,  # Could be calculated based on model confidence
            time_to_failure=None,  # Would need more sophisticated calculation
            failure_type=None,
            severity_level=self._get_severity_level(final_probability),
            contributing_factors=[],
            recommendations=self._get_recommendations(final_probability)
        )
        
        # Store prediction history
        self.prediction_history.append(prediction)
        
        return prediction
    
    def _get_severity_level(self, probability: float) -> str:
        """Get severity level based on failure probability"""
        if probability >= 0.8:
            return 'critical'
        elif probability >= 0.6:
            return 'high'
        elif probability >= 0.4:
            return 'medium'
        else:
            return 'low'
    
    def _get_recommendations(self, probability: float) -> List[str]:
        """Get recommendations based on failure probability"""
        recommendations = []
        
        if probability >= 0.8:
            recommendations.extend([
                "Immediate system shutdown recommended",
                "Contact system administrator immediately",
                "Prepare backup systems"
            ])
        elif probability >= 0.6:
            recommendations.extend([
                "Schedule maintenance within 4 hours",
                "Monitor system closely",
                "Prepare contingency plans"
            ])
        elif probability >= 0.4:
            recommendations.extend([
                "Schedule maintenance within 24 hours",
                "Review system logs",
                "Check component health"
            ])
        else:
            recommendations.append("Continue normal monitoring")
        
        return recommendations
    
    def get_system_health(self) -> SystemHealth:
        """Get overall system health status"""
        timestamp = datetime.now()
        
        # Calculate component health scores
        component_health = {}
        for component, health_scores in self.component_health.items():
            if health_scores:
                component_health[component] = float(health_scores[-1])  # Convert to Python float
        
        # Calculate overall health
        if component_health:
            overall_health = float(np.mean(list(component_health.values())))  # Convert to Python float
        else:
            overall_health = 1.0
        
        # Count recent anomalies
        recent_anomalies = 0
        if self.prediction_history:
            cutoff_time = timestamp - timedelta(hours=24)
            recent_anomalies = sum(
                1 for pred in self.prediction_history 
                if pred.timestamp > cutoff_time and pred.failure_probability > 0.5
            )
        
        # Calculate failure risk
        failure_risk = 0.0
        if self.prediction_history:
            recent_predictions = [
                pred for pred in self.prediction_history 
                if pred.timestamp > timestamp - timedelta(hours=1)
            ]
            if recent_predictions:
                failure_risk = float(np.mean([pred.failure_probability for pred in recent_predictions]))  # Convert to Python float
        
        return SystemHealth(
            timestamp=timestamp,
            overall_health_score=overall_health,
            component_health=component_health,
            recent_anomalies=recent_anomalies,
            failure_risk=failure_risk,
            maintenance_needed=failure_risk > 0.6
        )
