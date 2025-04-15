import requests
import numpy as np

# Dummy input: 30 days x 6 features
sample_input = np.random.rand(30, 6).tolist()

try:
    response = requests.post(
        "http://127.0.0.1:5000/predict",
        json={"input": sample_input},
        timeout=5
    )
    print("Response:", response.json())
except requests.exceptions.Timeout:
    print("❌ Request timed out.")
except requests.exceptions.RequestException as e:
    print("❌ Request failed:", e)