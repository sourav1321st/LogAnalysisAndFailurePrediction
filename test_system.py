#!/usr/bin/env python3
"""
Test script for the Log Analysis and Failure Prediction System
"""

import requests
import json
import time

# API base URL
API_BASE = "http://localhost:8000"

def test_health():
    """Test the health endpoint"""
    print("🔍 Testing API Health...")
    try:
        response = requests.get(f"{API_BASE}/health")
        if response.status_code == 200:
            print("✅ API is healthy!")
            return True
        else:
            print(f"❌ API health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to API: {e}")
        return False

def test_log_analysis():
    """Test log analysis with sample data"""
    print("\n📊 Testing Log Analysis...")
    
    # Read test logs
    with open("test_logs.txt", "r") as f:
        log_lines = [line.strip() for line in f.readlines() if line.strip()]
    
    # Test with first 10 lines
    test_logs = log_lines[:10]
    
    payload = {
        "log_lines": test_logs
    }
    
    try:
        response = requests.post(f"{API_BASE}/analyze", json=payload)
        if response.status_code == 200:
            result = response.json()
            print("✅ Log analysis completed!")
            print(f"   Templates found: {result['results']['parsing_stats']['total_templates']}")
            print(f"   Unique templates: {result['results']['unique_templates']}")
            print(f"   Anomalies detected: {result['results']['anomaly_detection']['anomalies_detected']}")
            return True
        else:
            print(f"❌ Log analysis failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Log analysis error: {e}")
        return False

def test_failure_prediction():
    """Test failure prediction with different scenarios"""
    print("\n⚠️ Testing Failure Prediction...")
    
    # Scenario 1: Normal operation
    normal_sequence = [
        "INFO [DataNode] Starting block recovery",
        "INFO [DataNode] Block recovery completed successfully",
        "INFO [NameNode] Processing block report",
        "INFO [DataNode] Heartbeat sent to NameNode",
        "INFO [DataNode] Starting block recovery"
    ]
    
    # Scenario 2: Warning signs
    warning_sequence = [
        "WARN [DataNode] Low disk space on /data/disk1",
        "ERROR [DataNode] Failed to write block",
        "WARN [DataNode] Connection timeout to NameNode",
        "ERROR [DataNode] Failed to write block",
        "WARN [DataNode] High memory usage detected"
    ]
    
    # Scenario 3: Critical failure
    critical_sequence = [
        "ERROR [DataNode] Failed to write block",
        "CRITICAL [DataNode] System failure detected",
        "ERROR [DataNode] Failed to write block",
        "CRITICAL [DataNode] Multiple disk failures detected",
        "CRITICAL [DataNode] System shutdown initiated"
    ]
    
    scenarios = [
        ("Normal Operation", normal_sequence),
        ("Warning Signs", warning_sequence),
        ("Critical Failure", critical_sequence)
    ]
    
    for name, sequence in scenarios:
        print(f"\n   Testing {name}:")
        payload = {
            "log_sequence": sequence
        }
        
        try:
            response = requests.post(f"{API_BASE}/predict-failure", json=payload)
            if response.status_code == 200:
                result = response.json()
                print(f"     ✅ Failure Probability: {result['failure_probability']:.1%}")
                print(f"     ✅ Confidence Score: {result['confidence_score']:.1%}")
                print(f"     ✅ Severity Level: {result['severity_level'].upper()}")
                print(f"     ✅ Recommendations: {result['recommendations'][0]}")
            else:
                print(f"     ❌ Failed: {response.status_code}")
        except Exception as e:
            print(f"     ❌ Error: {e}")

def test_system_health():
    """Test system health endpoint"""
    print("\n🏥 Testing System Health...")
    
    try:
        response = requests.get(f"{API_BASE}/system-health")
        if response.status_code == 200:
            result = response.json()
            print("✅ System health retrieved!")
            print(f"   Overall Health Score: {result['health_score']:.1%}")
            print(f"   Failure Risk: {result['failure_risk']:.1%}")
            print(f"   Recent Anomalies: {result['recent_anomalies']}")
            print(f"   Maintenance Needed: {result['maintenance_needed']}")
            return True
        else:
            print(f"❌ System health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ System health error: {e}")
        return False

def test_models_status():
    """Test models status"""
    print("\n🤖 Testing Models Status...")
    
    try:
        response = requests.get(f"{API_BASE}/models")
        if response.status_code == 200:
            result = response.json()
            print("✅ Models status retrieved!")
            print(f"   Anomaly Detector: {result['anomaly_detector']['type']}")
            print(f"   Methods: {', '.join(result['anomaly_detector']['methods'])}")
            print(f"   Failure Predictor: ML + Early Warning")
            return True
        else:
            print(f"❌ Models status failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Models status error: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 LOG ANALYSIS & FAILURE PREDICTION SYSTEM TEST")
    print("=" * 60)
    
    # Test API health
    if not test_health():
        print("\n❌ API is not available. Please start the server first:")
        print("   python -m uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000")
        return
    
    # Test all components
    test_log_analysis()
    test_failure_prediction()
    test_system_health()
    test_models_status()
    
    print("\n" + "=" * 60)
    print("🎉 TESTING COMPLETED!")
    print("\n📋 Next Steps:")
    print("   1. Open the dashboard: frontend/index.html")
    print("   2. Explore API docs: http://localhost:8000/docs")
    print("   3. Train on more data: python scripts/train_models.py --dataset openstack")
    print("   4. Analyze your own logs using the API endpoints")

if __name__ == "__main__":
    main()
