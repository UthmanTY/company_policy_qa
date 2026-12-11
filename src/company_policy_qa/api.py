from contextlib import asynccontextmanager

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from company_policy_qa.ingestion import load_policy_documents
from company_policy_qa.chunking import create_chunks
from company_policy_qa.retrieval import (
    load_embedding_model,
    generate_embeddings,
    search_chunks,
)
from company_policy_qa.generation import (
    REFUSAL_ANSWER,
    create_gemini_client,
    generate_answer,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the RAG components when the application starts."""

    documents = load_policy_documents()
    chunks = create_chunks(documents)

    embedding_model = load_embedding_model()
    chunk_embeddings = generate_embeddings(
        embedding_model,
        chunks,
    )

    gemini_client = create_gemini_client()

    app.state.documents = documents
    app.state.chunks = chunks
    app.state.embedding_model = embedding_model
    app.state.chunk_embeddings = chunk_embeddings
    app.state.gemini_client = gemini_client

    yield


app = FastAPI(
    title="Company Policy Q&A Assistant",
    description="A RAG-powered assistant for answering company policy questions.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    """Return validation errors in the required API format."""

    return JSONResponse(
        status_code=422,
        content={
            "error": (
                "Invalid request. Provide a question containing "
                "1 to 1000 characters."
            )
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    """Return any unexpected failure as a JSON 500, never plain text."""

    logger.exception("Unhandled error.", exc_info=exc)

    return JSONResponse(
        status_code=500,
        content={"error": "An internal error occurred."},
    )


class QuestionRequest(BaseModel):
    """Validate incoming question requests."""

    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be empty or whitespace.")

        return value


class Citation(BaseModel):
    doc_id: str
    section: str
    quote: str


class QuestionResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    citations: list[Citation]


@app.get("/health")
async def health_check():
    """Check whether the API is running."""

    return {"status": "ok"}


@app.post("/ask", response_model=QuestionResponse)
def ask_question(
    request: Request,
    payload: QuestionRequest,
):
    """Answer a question using company policy documents."""

    try:
        retrieved_chunks = search_chunks(
            request.app.state.embedding_model,
            payload.question,
            request.app.state.chunks,
            request.app.state.chunk_embeddings,
            top_k=10,
            min_score=0.0,
        )

        result = generate_answer(
            request.app.state.gemini_client,
            payload.question,
            retrieved_chunks,
        )

        if not result["answered"]:
            # Always use the fixed refusal text, so a refusal can never
            # include a guess written by the model.
            return {
                "question": payload.question,
                "answered": False,
                "answer": REFUSAL_ANSWER,
                "citations": [],
            }

        return {
            "question": payload.question,
            "answered": True,
            "answer": result["answer"],
            "citations": result["citations"],
        }

    except Exception:
        logger.exception("Failed to process question.")

        return JSONResponse(
            status_code=500,
            content={
                "error": (
                    "An internal error occurred while "
                    "processing the question."
                )
            },
        )
