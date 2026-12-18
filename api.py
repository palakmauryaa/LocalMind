import os
import time
import requests

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="LocalMind AI")

MODEL = os.getenv("LOCALMIND_MODEL", "qwen2.5:1.5b")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)


@app.get("/")
def home():
    return {"message": "Welcome to LocalMind AI"}


@app.get("/health")
def health():
    return {"status": "running"}


@app.post("/ask")
def ask(data: ChatRequest):

    start = time.perf_counter()

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": data.question
            }
        ],
        "stream": False
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        return {
            "question": data.question,
            "answer": result["message"]["content"],
            "model": MODEL,
            "latency": round(
                time.perf_counter() - start, 2
            )
        }

    except requests.exceptions.Timeout:
        raise HTTPException(
            status_code=504,
            detail="Model response timed out"
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with Ollama"
        )