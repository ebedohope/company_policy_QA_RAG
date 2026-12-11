import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rag import PolicyRAGEngine

engine: PolicyRAGEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine 
    engine = PolicyRAGEngine(top_k=7, similarity_threshold=0.22)
    yield


app = FastAPI(title="Kestrel Nova Policy Q&A Assistant", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "Invalid request: 'question' must be 1 to 1000 characters."})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask_question(payload: AskRequest):
    if engine is None:
        return JSONResponse(status_code=500, content={"error": "RAG engine is not initialized."})
    try:
        result = engine.ask(payload.question)
        return JSONResponse(status_code=200, content=result)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Failed to process question: {exc}"})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)