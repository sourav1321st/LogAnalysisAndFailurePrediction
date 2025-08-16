#!/usr/bin/env python3
"""
Quick test of the log analysis system
"""

import requests
import json

def quick_test():
    print("🚀 QUICK SYSTEM TEST")
    print("=" * 40)
    
    # Test 1: Health check
    print("1. Testing API Health...")
    try:
        response = requests.get("http://localhost:8000/health")
        print(f"   ✅ API Status: {response.status_code}")
    except Exception as e:
        print(f"   ❌ API Error: {e}")
        return
    
    # Test 2: Simple log analysis
    print("\n2. Testing Log Analysis...")
    test_logs = [
        "INFO [DataNode] Starting block recovery for blk_123456",
        "ERROR [DataNode] Failed to write block blk_123456",
        "WARN [DataNode] Low disk space on /data/disk1",
        "CRITICAL [DataNode] System failure detected",
        "INFO [NameNode] Processing block report"
    ]
    
    try:
        response = requests.post(
            "http://localhost:8000/analyze",
            json={"log_lines": test_logs}
        )
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Analysis completed!")
            print(f"   📊 Templates found: {result['results']['parsing_stats']['total_templates']}")
            print(f"   📊 Unique templates: {result['results']['unique_templates']}")
        else:
            print(f"   ❌ Analysis failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Analysis error: {e}")
    
    # Test 3: Failure prediction
    print("\n3. Testing Failure Prediction...")
    sequence = [
        "INFO [DataNode] Starting block recovery",
        "ERROR [DataNode] Failed to write block",
        "WARN [DataNode] Low disk space",
        "ERROR [DataNode] Connection timeout",
        "CRITICAL [DataNode] System failure detected"
    ]
    
    try:
        response = requests.post(
            "http://localhost:8000/predict-failure",
            json={"log_sequence": sequence}
        )
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Prediction completed!")
            print(f"   ⚠️ Failure Probability: {result['failure_probability']:.1%}")
            print(f"   🎯 Confidence Score: {result['confidence_score']:.1%}")
            print(f"   🚨 Severity Level: {result['severity_level'].upper()}")
        else:
            print(f"   ❌ Prediction failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Prediction error: {e}")
    
    # Test 4: System health
    print("\n4. Testing System Health...")
    try:
        response = requests.get("http://localhost:8000/system-health")
        if response.status_code == 200:
            result = response.json()
            print(f"   ✅ Health check completed!")
            print(f"   🏥 Overall Health: {result.get('health_score', 'N/A')}")
            print(f"   ⚠️ Failure Risk: {result.get('failure_risk', 'N/A')}")
        else:
            print(f"   ❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Health check error: {e}")
    
    print("\n" + "=" * 40)
    print("🎉 QUICK TEST COMPLETED!")
    print("\n📋 Your test log data is in: test_logs.txt")
    print("📋 Full test script: test_system.py")
    print("🌐 Dashboard: frontend/index.html")
    print("📚 API Docs: http://localhost:8000/docs")

if __name__ == "__main__":
    quick_test()
