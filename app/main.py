
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from typing import Literal

from app.rag_pipeline import answer_question
from app.ingest import ingest_documents

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "documents"

app = FastAPI(
    title="RAG Company Knowledge Chatbot",
    description="AI-powered company document question answering system",
    version="1.0.0"
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=2)
    history: list[HistoryMessage] = Field(default_factory=list)


class Citation(BaseModel):
    source: str
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]


@app.get("/")
def home():
    return {
        "message": "RAG Company Knowledge Chatbot is running!"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        history = [
            item.model_dump()
            for item in request.history
        ]

        result = answer_question(
            request.question,
            history
        )

        return result

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Chat processing failed: {str(e)}"
        )


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".txt":
        raise HTTPException(
            status_code=400,
            detail="Only .txt files are supported."
        )

    try:
        DOCS_DIR.mkdir(exist_ok=True)

        filename = Path(file.filename).name
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 5 MB limit."
            )

        content.decode("utf-8")

        destination = DOCS_DIR / filename
        destination.write_bytes(content)

        ingest_documents()

        return {
            "message": "Document uploaded and indexed successfully.",
            "filename": filename
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(e)}"
        )
