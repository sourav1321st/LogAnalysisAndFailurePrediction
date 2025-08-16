"""
Main FastAPI Application

Provides REST API endpoints for log analysis and failure prediction
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import uvicorn
import asyncio
import json
from datetime import datetime, timedelta
import logging

# Import our modules
from app.models.log_parser import LogParser
from app.models.anomaly_detector import EnsembleAnomalyDetector, DeepLogDetector
from app.models.failure_predictor import FailurePredictionSystem, SystemHealth
from app.data.loghub_downloader import LogHubDownloader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Log Analysis & Failure Prediction API",
    description="API for analyzing system logs and predicting failures",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for API requests/responses
class LogAnalysisRequest(BaseModel):
    log_lines: List[str]
    dataset_name: Optional[str] = "hdfs_v1"
    analysis_type: str = "anomaly"  # "anomaly", "failure", "both"

class LogAnalysisResponse(BaseModel):
    analysis_id: str
    status: str
    results: Dict[str, Any]
    timestamp: datetime
    processing_time: float

class FailurePredictionRequest(BaseModel):
    log_sequence: List[str]
    component_health: Optional[Dict[str, float]] = None
    prediction_horizon: Optional[int] = 24

class FailurePredictionResponse(BaseModel):
    prediction_id: str
    failure_probability: float
    confidence_score: float
    severity_level: str
    time_to_failure: Optional[str]
    recommendations: List[str]
    contributing_factors: List[str]
    timestamp: datetime

class SystemHealthResponse(BaseModel):
    overall_health_score: float
    component_health: Dict[str, float]
    recent_anomalies: int
    failure_risk: float
    maintenance_needed: bool
    timestamp: datetime

class TrainingRequest(BaseModel):
    dataset_name: str
    model_type: str = "ensemble"  # "deeplog", "loganomaly", "ensemble"
    parameters: Optional[Dict[str, Any]] = None

class TrainingResponse(BaseModel):
    training_id: str
    status: str
    model_info: Dict[str, Any]
    metrics: Optional[Dict[str, float]] = None
    timestamp: datetime

# Global variables for models and state
log_parser = None
anomaly_detector = None
failure_predictor = None
downloader = None
active_connections = []

# Initialize components
def initialize_components():
    """Initialize all ML components"""
    global log_parser, anomaly_detector, failure_predictor, downloader
    
    try:
        # Initialize log parser
        log_parser = LogParser(method="hybrid")
        
        # Initialize anomaly detector
        anomaly_detector = EnsembleAnomalyDetector(
            methods=["deeplog", "loganomaly", "isolation_forest"],
            weights=[0.4, 0.3, 0.3]
        )
        
        # Initialize failure predictor
        failure_predictor = FailurePredictionSystem(
            use_early_warning=True,
            use_ml_prediction=True,
            ml_model_type="random_forest"
        )
        
        # Initialize downloader
        downloader = LogHubDownloader()
        
        logger.info("All components initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")
        raise

# Initialize on startup
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup"""
    initialize_components()

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "components": {
            "log_parser": log_parser is not None,
            "anomaly_detector": anomaly_detector is not None,
            "failure_predictor": failure_predictor is not None,
            "downloader": downloader is not None
        }
    }

# Log analysis endpoint
@app.post("/analyze", response_model=LogAnalysisResponse)
async def analyze_logs(request: LogAnalysisRequest, background_tasks: BackgroundTasks):
    """Analyze log lines for anomalies and patterns"""
    start_time = datetime.now()
    
    try:
        # Parse logs
        templates = log_parser.parse_logs(request.log_lines)
        
        # Extract template sequences
        template_sequences = []
        for template in templates:
            if template.template:
                template_sequences.append(template.template)
        
        results = {
            "parsing_stats": log_parser.get_statistics(),
            "templates_found": len(templates),
            "unique_templates": len(set(template_sequences))
        }
        
        # Perform anomaly detection if requested
        if request.analysis_type in ["anomaly", "both"]:
            try:
                # Convert to sequences for anomaly detection
                sequences = [template_sequences] if template_sequences else [[]]
                
                # Detect anomalies
                is_anomalous, anomaly_scores = anomaly_detector.predict(sequences)
                
                results["anomaly_detection"] = {
                    "anomalies_detected": sum(is_anomalous),
                    "anomaly_scores": anomaly_scores,
                    "is_anomalous": is_anomalous
                }
                
            except Exception as e:
                logger.error(f"Anomaly detection failed: {e}")
                results["anomaly_detection"] = {"error": str(e)}
        
        # Perform failure prediction if requested
        if request.analysis_type in ["failure", "both"]:
            try:
                if template_sequences:
                    prediction = failure_predictor.predict_failure(
                        template_sequences, 
                        anomaly_scores[0] if 'anomaly_detection' in results else 0.0
                    )
                    
                    results["failure_prediction"] = {
                        "failure_probability": prediction.failure_probability,
                        "confidence_score": prediction.confidence_score,
                        "severity_level": prediction.severity_level,
                        "recommendations": prediction.recommendations
                    }
                
            except Exception as e:
                logger.error(f"Failure prediction failed: {e}")
                results["failure_prediction"] = {"error": str(e)}
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return LogAnalysisResponse(
            analysis_id=f"analysis_{int(start_time.timestamp())}",
            status="completed",
            results=results,
            timestamp=datetime.now(),
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Log analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Failure prediction endpoint
@app.post("/predict-failure", response_model=FailurePredictionResponse)
async def predict_failure(request: FailurePredictionRequest):
    """Predict system failure based on log sequence"""
    try:
        # Update component health if provided
        if request.component_health:
            for component, health in request.component_health.items():
                failure_predictor.update_component_health(component, health)
        
        # Predict failure
        prediction = failure_predictor.predict_failure(
            request.log_sequence,
            anomaly_score=0.5  # Default, could be calculated from sequence
        )
        
        return FailurePredictionResponse(
            prediction_id=f"prediction_{int(datetime.now().timestamp())}",
            failure_probability=prediction.failure_probability,
            confidence_score=prediction.confidence_score,
            severity_level=prediction.severity_level,
            time_to_failure=str(prediction.time_to_failure) if prediction.time_to_failure else None,
            recommendations=prediction.recommendations,
            contributing_factors=prediction.contributing_factors,
            timestamp=prediction.timestamp
        )
        
    except Exception as e:
        logger.error(f"Failure prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# System health endpoint
@app.get("/system-health", response_model=SystemHealthResponse)
async def get_system_health():
    """Get current system health status"""
    try:
        health = failure_predictor.get_system_health()
        
        return SystemHealthResponse(
            overall_health_score=health.overall_health_score,
            component_health=health.component_health,
            recent_anomalies=health.recent_anomalies,
            failure_risk=health.failure_risk,
            maintenance_needed=health.maintenance_needed,
            timestamp=health.timestamp
        )
        
    except Exception as e:
        logger.error(f"Failed to get system health: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Dataset management endpoints
@app.get("/datasets")
async def get_available_datasets():
    """Get list of available datasets"""
    try:
        return {
            "available": downloader.get_available_datasets(),
            "downloaded": downloader.get_downloaded_datasets()
        }
    except Exception as e:
        logger.error(f"Failed to get datasets: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/datasets/{dataset_name}")
async def get_dataset_info(dataset_name: str):
    """Get information about a specific dataset"""
    try:
        return downloader.get_dataset_info(dataset_name)
    except Exception as e:
        logger.error(f"Failed to get dataset info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/datasets/{dataset_name}/download")
async def download_dataset(dataset_name: str, background_tasks: BackgroundTasks):
    """Download a specific dataset"""
    try:
        filepath = downloader.download_dataset(dataset_name)
        return {
            "status": "downloaded",
            "filepath": filepath,
            "dataset": dataset_name
        }
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Model training endpoint
@app.post("/train", response_model=TrainingResponse)
async def train_model(request: TrainingRequest, background_tasks: BackgroundTasks):
    """Train ML models on a specific dataset"""
    training_id = f"training_{int(datetime.now().timestamp())}"
    
    try:
        # Start training in background
        background_tasks.add_task(
            train_model_background,
            training_id,
            request.dataset_name,
            request.model_type,
            request.parameters or {}
        )
        
        return TrainingResponse(
            training_id=training_id,
            status="started",
            model_info={
                "dataset": request.dataset_name,
                "model_type": request.model_type,
                "parameters": request.parameters
            },
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Failed to start training: {e}")
        raise HTTPException(status_code=500, detail=str(e))

async def train_model_background(training_id: str, dataset_name: str, 
                               model_type: str, parameters: Dict[str, Any]):
    """Background task for model training"""
    try:
        logger.info(f"Starting training {training_id} for {dataset_name}")
        
        # Load dataset
        if dataset_name.startswith("hdfs"):
            version = dataset_name.split("_")[1]
            log_df, labels_df = downloader.load_hdfs_dataset(version)
        elif dataset_name == "openstack":
            log_df, labels_df = downloader.load_openstack_dataset()
        else:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        # Parse logs
        log_lines = log_df['content'].tolist()
        templates = log_parser.parse_logs(log_lines)
        
        # Extract template sequences
        template_sequences = []
        for template in templates:
            if template.template:
                template_sequences.append(template.template)
        
        # Train models
        if model_type == "ensemble":
            anomaly_detector.fit([template_sequences], **parameters)
        elif model_type == "deeplog":
            # Train DeepLog specifically
            deeplog_detector = DeepLogDetector(**parameters)
            deeplog_detector.fit([template_sequences])
        
        logger.info(f"Training {training_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Training {training_id} failed: {e}")

# WebSocket endpoint for real-time monitoring
@app.websocket("/ws/monitoring")
async def websocket_monitoring(websocket: WebSocket):
    """WebSocket endpoint for real-time monitoring"""
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        while True:
            # Send periodic health updates
            health = failure_predictor.get_system_health()
            
            await websocket.send_text(json.dumps({
                "type": "health_update",
                "data": {
                    "overall_health_score": health.overall_health_score,
                    "failure_risk": health.failure_risk,
                    "recent_anomalies": health.recent_anomalies,
                    "maintenance_needed": health.maintenance_needed,
                    "timestamp": health.timestamp.isoformat()
                }
            }))
            
            await asyncio.sleep(30)  # Update every 30 seconds
            
    except WebSocketDisconnect:
        active_connections.remove(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        if websocket in active_connections:
            active_connections.remove(websocket)

# Model management endpoints
@app.get("/models")
async def get_models():
    """Get information about trained models"""
    try:
        return {
            "anomaly_detector": {
                "type": type(anomaly_detector).__name__,
                "methods": anomaly_detector.methods if hasattr(anomaly_detector, 'methods') else [],
                "weights": anomaly_detector.weights if hasattr(anomaly_detector, 'weights') else []
            },
            "failure_predictor": {
                "use_early_warning": failure_predictor.use_early_warning,
                "use_ml_prediction": failure_predictor.use_ml_prediction
            }
        }
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/save")
async def save_models():
    """Save trained models to disk"""
    try:
        # Save models
        models_dir = downloader.data_dir / "models"
        models_dir.mkdir(exist_ok=True)
        
        # Save anomaly detector
        if hasattr(anomaly_detector, 'save_model'):
            anomaly_detector.save_model(str(models_dir / "anomaly_detector.pkl"))
        
        # Save failure predictor
        if hasattr(failure_predictor.ml_predictor, 'save_model'):
            failure_predictor.ml_predictor.save_model(str(models_dir / "failure_predictor.pkl"))
        
        return {"status": "saved", "models_dir": str(models_dir)}
        
    except Exception as e:
        logger.error(f"Failed to save models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/load")
async def load_models():
    """Load trained models from disk"""
    try:
        models_dir = downloader.data_dir / "models"
        
        # Load models
        anomaly_model_path = models_dir / "anomaly_detector.pkl"
        failure_model_path = models_dir / "failure_predictor.pkl"
        
        if anomaly_model_path.exists():
            anomaly_detector.load_model(str(anomaly_model_path))
        
        if failure_model_path.exists():
            failure_predictor.ml_predictor.load_model(str(failure_model_path))
        
        return {"status": "loaded"}
        
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Log Analysis & Failure Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "analyze": "/analyze",
            "predict-failure": "/predict-failure",
            "system-health": "/system-health",
            "datasets": "/datasets",
            "train": "/train",
            "models": "/models",
            "websocket": "/ws/monitoring"
        },
        "documentation": "/docs"
    }

if __name__ == "__main__":
    uvicorn.run(
        "app.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
