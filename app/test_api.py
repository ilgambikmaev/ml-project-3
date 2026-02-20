from fastapi.testclient import TestClient
from app.main import app  

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()
    assert response.json()["message"] == "Привет! Это LLMOps API. Используй /predict для анализа текста."

def test_predict_positive():
    payload = {"text": "I love Python"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert isinstance(data["result"], list)
    assert data["result"][0]["label"] in ["POSITIVE", "NEGATIVE"]

def test_predict_negative():
    payload = {"text": "I hate bugs"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert isinstance(data["result"], list)
    assert data["result"][0]["label"] in ["POSITIVE", "NEGATIVE"]

def test_predict_empty_text():
    payload = {"text": ""}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "result" in data