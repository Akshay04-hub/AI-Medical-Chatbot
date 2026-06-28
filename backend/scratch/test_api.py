import os
import sys
import json
import logging

# Ensure backend root is in sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_BACKEND_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

from app import create_app
from config import TestingConfig

logging.basicConfig(level=logging.INFO)

def test_predictions():
    # Use testing configuration (avoids real MongoDB connection or fails gracefully)
    app = create_app(config=TestingConfig())
    client = app.test_client()

    print("\n--- Testing API Predict Endpoint ---")
    
    # Test case 1: High confidence prediction (Common Cold)
    payload_cold = {"text": "I have continuous sneezing, runny nose, and shivering."}
    print(f"Request: {payload_cold}")
    response = client.post("/api/predict/", json=payload_cold)
    print(f"Status Code: {response.status_code}")
    print("Response JSON:")
    print(json.dumps(response.get_json(), indent=2))

    # Test case 2: Low confidence prediction
    payload_low = {"text": "I have fever."}
    print(f"\nRequest: {payload_low}")
    response = client.post("/api/predict/", json=payload_low)
    print(f"Status Code: {response.status_code}")
    print("Response JSON:")
    print(json.dumps(response.get_json(), indent=2))

if __name__ == "__main__":
    test_predictions()
