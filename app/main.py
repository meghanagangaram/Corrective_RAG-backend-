from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader

from app.config import settings
from app.models.schemas import HealthResponse, QueryRequest, QueryResponse, UploadResponse
from app.services.pipeline import pipeline
from app.services.vector_store import chunk_text, vector_store

app = FastAPI(
    title="Corrective RAG API",
    description="Retrieval-Augmented Generation with verification and correction loops.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        documents_indexed=vector_store.count(),
        llm_configured=bool(settings.openai_api_key),
    )


@app.post("/query", response_model=QueryResponse)
def query_rag(body: QueryRequest) -> QueryResponse:
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    return pipeline.run(body.query.strip(), body.max_iterations)


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    filename = file.filename or "document.txt"
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        from io import BytesIO

        reader = PdfReader(BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = content.decode("utf-8", errors="ignore")

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text in file.")

    added = vector_store.add_documents(chunks, source=filename)
    return UploadResponse(
        filename=filename,
        chunks_added=added,
        message=f"Indexed {added} chunks from {filename}.",
    )


@app.post("/seed")
def seed_sample_data() -> UploadResponse:
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_knowledge.txt"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample knowledge file not found.")

    text = sample_path.read_text(encoding="utf-8")
    chunks = chunk_text(text)
    added = vector_store.add_documents(chunks, source="sample_knowledge.txt")
    return UploadResponse(
        filename="sample_knowledge.txt",
        chunks_added=added,
        message="Sample knowledge base seeded.",
    )
