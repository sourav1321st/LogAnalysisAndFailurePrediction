#!/usr/bin/env python3
"""
API Endpoint Test Script
Tests all endpoints to ensure they're working correctly
"""

import requests
import json
import time
from datetime import datetime

# Configuration
API_BASE = "http://localhost:8000"
TEST_LOGS = [
    "2024-01-15 10:30:15 INFO [DataNode] Starting block recovery for blk_123456",
    "2024-01-15 10:30:16 INFO [DataNode] Block recovery completed successfully for blk_123456",
    "2024-01-15 10:30:17 INFO [NameNode] Processing block report from DataNode dn-001",
    "2024-01-15 10:30:18 WARN [DataNode] Low disk space on /data/disk1",
    "2024-01-15 10:30:19 ERROR [DataNode] Failed to write block blk_123456 to disk"
]

def test_endpoint(endpoint, method="GET", data=None, description=""):
    """Test a single endpoint"""
    url = f"{API_BASE}{endpoint}"
    headers = {"Content-Type": "application/json"}
    
    print(f"\n🔍 Testing {description or endpoint}")
    print(f"   URL: {url}")
    print(f"   Method: {method}")
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=10)
        elif method == "POST":
            response = requests.post(url, headers=headers, json=data, timeout=10)
        else:
            print(f"   ❌ Unsupported method: {method}")
            return False
            
        print(f"   Status: {response.status_code}")
        
        if response.status_code == 200:
            try:
                result = response.json()
                print(f"   ✅ Success: {json.dumps(result, indent=2)[:200]}...")
                return True
            except json.JSONDecodeError:
                print(f"   ⚠️ Response is not JSON: {response.text[:100]}...")
                return True
        else:
            print(f"   ❌ Error: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"   ❌ Connection Error: Could not connect to {url}")
        return False
    except requests.exceptions.Timeout:
        print(f"   ❌ Timeout: Request timed out")
        return False
    except Exception as e:
        print(f"   ❌ Exception: {str(e)}")
        return False

def main():
    print("🚀 Starting API Endpoint Tests")
    print("=" * 50)
    
    # Test basic health endpoint
    if not test_endpoint("/health", description="Health Check"):
        print("\n❌ Health check failed. Make sure the API server is running!")
        print("   Run: python -m uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000")
        return
    
    # Test system health
    test_endpoint("/system-health", description="System Health")
    
    # Test model status
    test_endpoint("/models", description="Model Status")
    
    # Test log analysis
    analysis_data = {
        "log_lines": TEST_LOGS,
        "analysis_type": "both"
    }
    test_endpoint("/analyze", method="POST", data=analysis_data, description="Log Analysis")
    
    # Test failure prediction
    prediction_data = {
        "log_sequence": TEST_LOGS,
        "component_health": {
            "DataNode": 0.7,
            "NameNode": 0.8,
            "Network": 0.6
        }
    }
    test_endpoint("/predict-failure", method="POST", data=prediction_data, description="Failure Prediction")
    
    # Test dataset info
    test_endpoint("/datasets", description="Dataset Information")
    
    print("\n" + "=" * 50)
    print("✅ API Endpoint Tests Completed!")
    print("\n📝 Next Steps:")
    print("1. If all tests passed, your API is working correctly")
    print("2. Open frontend/index.html in your browser")
    print("3. Try analyzing the test logs")
    print("4. Check browser console for any JavaScript errors")

if __name__ == "__main__":
    main()
