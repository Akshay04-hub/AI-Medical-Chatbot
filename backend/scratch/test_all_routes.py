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

logging.basicConfig(level=logging.WARNING)

def run_tests():
    app = create_app(config=TestingConfig())
    client = app.test_client()

    print("\n==========================================")
    print("Testing Module 4 REST APIs")
    print("==========================================\n")

    # 1. POST /api/predict/ with low confidence
    print("--- POST /api/predict/ (Low Confidence) ---")
    payload = {"text": "I have shivering."}
    res = client.post("/api/predict/", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 2. POST /api/predict/ with high confidence (Common Cold - MINOR)
    print("--- POST /api/predict/ (High Confidence - MINOR) ---")
    payload = {
        "text": "I have continuous sneezing, chills, fatigue, cough, high fever, headache, swelled lymph nodes, malaise, phlegm, throat irritation, redness of eyes, sinus pressure, runny nose, congestion, chest pain, loss of smell, and muscle pain."
    }
    res = client.post("/api/predict/", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 3. POST /api/predict/ with high confidence (Heart Attack - SEVERE)
    print("--- POST /api/predict/ (High Confidence - SEVERE) ---")
    payload = {
        "text": "I feel vomiting, breathlessness, sweating, and chest pain."
    }
    res = client.post("/api/predict/", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 4. POST /api/recommend/severity
    print("--- POST /api/recommend/severity ---")
    payload = {"disease": "Heart Attack"}
    res = client.post("/api/recommend/severity", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 5. POST /api/recommend/medicine
    print("--- POST /api/recommend/medicine ---")
    payload = {"disease": "Common Cold"}
    res = client.post("/api/recommend/medicine", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 6. POST /api/recommend/doctor
    print("--- POST /api/recommend/doctor ---")
    payload = {"disease": "Heart Attack"}
    res = client.post("/api/recommend/doctor", json=payload)
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

    # 7. GET /api/recommend/diseases
    print("--- GET /api/recommend/diseases ---")
    res = client.get("/api/recommend/diseases")
    print(f"Status: {res.status_code}")
    # Print first few lines of the list
    data = res.get_json()
    if data and "data" in data:
        print(f"Total diseases: {data['data'].get('total')}")
        print(f"Diseases (first 5): {data['data'].get('diseases')[:5]}")
    else:
        print(data)
    print()

    # 8. GET /api/recommend/health
    print("--- GET /api/recommend/health ---")
    res = client.get("/api/recommend/health")
    print(f"Status: {res.status_code}")
    print(json.dumps(res.get_json(), indent=2))
    print()

if __name__ == "__main__":
    run_tests()
