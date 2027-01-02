import os
import time
import requests
from rag_service import (
    build_index,
    retrieve,
    generate_answer
)


from fastapi import File, UploadFile, HTTPException
from uuid import uuid4
from document_service import extract_pdf
from pypdf.errors import PdfReadError

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from chat_routes import router as chat_router
from chat_service import get_conversation, save_turn
from chat_schemas import Message
app = FastAPI(title="LocalMind AI")
app.include_router(chat_router)

MODEL = os.getenv("LOCALMIND_MODEL", "qwen2.5:1.5b")
OLLAMA_BASE_URL = os.getenv(
    "LOCALMIND_OLLAMA_URL",
    "http://127.0.0.1:11434"
)

OLLAMA_URL = OLLAMA_BASE_URL.rstrip("/") + "/api/chat"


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
documents = {}


@app.post("/upload")
def upload_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    content = file.file.read(10 * 1024 * 1024 + 1)

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB"
        )

    try:
        pages = extract_pdf(content)

    except (ValueError, PdfReadError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    document_id = str(uuid4())

    documents[document_id] = {
        "filename": file.filename,
        "pages": pages
    }

    preview = next(
        page["text"] for page in pages if page["text"]
    )

    return {
        "document_id": document_id,
        "filename": file.filename,
        "total_pages": len(pages),
        "preview": preview[:500]
    }
indexes = {}


@app.post("/documents/{document_id}/index")
def index_document(document_id: str):

    if document_id not in documents:
        raise HTTPException(404, "Document not found")

    try:
        index, chunks = build_index(
            documents[document_id]["pages"]
        )

    except requests.exceptions.RequestException:
        raise HTTPException(502, "Embedding model unavailable")

    indexes[document_id] = (index, chunks)

    return {
        "document_id": document_id,
        "total_chunks": len(chunks),
        "status": "indexed"
    }
class RAGRequest(BaseModel):

    document_id: str
    question: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = None


@app.post("/rag/ask")
def rag_ask(data: RAGRequest):

    start = time.perf_counter()

    if data.document_id not in indexes:
        raise HTTPException(
            404,
            "Document has not been indexed"
        )

    if data.conversation_id:
        get_conversation(data.conversation_id)

    index, chunks = indexes[data.document_id]

    user_message = Message(
        role="user",
        content=data.question,
        document_id=data.document_id
    )

    try:

        sources = retrieve(
            data.question, index, chunks
        )

        answer = generate_answer(
            data.question, sources
        )

    except requests.exceptions.RequestException:
        raise HTTPException(
            502, "Ollama request failed"
        )

    latency = round(time.perf_counter() - start, 2)

    if data.conversation_id:

        assistant_message = Message(
            role="assistant",
            content=answer,
            sources=sources,
            document_id=data.document_id,
            latency=latency
        )

        save_turn(
            data.conversation_id,
            user_message,
            assistant_message
        )

    return {
        "question": data.question,
        "answer": answer,
        "sources": sources,
        "latency": latency
    }