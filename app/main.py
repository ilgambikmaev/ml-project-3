from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline
from app.agent import run_agent
from app.recsys import get_recommendations

app = FastAPI(title="LLMOps Demo API")

class TextRequest(BaseModel):
    text: str

class UserRequest(BaseModel):
    message: str

classifier = pipeline("sentiment-analysis")

@app.get("/")
def read_root():
    return {"message": "Привет! Это LLMOps API. Используй /predict для анализа текста."}

@app.post("/predict")
def predict(request: TextRequest):
    result = classifier(request.text)
    return {"result": result}

@app.post("/chat")
def chat(request: UserRequest):
    return run_agent(request.message)

@app.get("/recommend/{user_id}")
def recommend(user_id: int):
    return get_recommendations(user_id)