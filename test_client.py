import requests

URL = "http://127.0.0.1:3000/predict"

payload = {
    "features": {
        "Store": 1,
        "Holiday_Flag": 0,        # 0 = No holiday, 1 = Holiday
        "Temperature": 45.3,
        "Fuel_Price": 2.95,
        "CPI": 211.0,
        "Unemployment": 7.9,
        "Year": 2025,
        "Month": 11,
        "Week": 40
    }
}

resp = requests.post(URL, json=payload, timeout=30)
print(resp.status_code, resp.text)
