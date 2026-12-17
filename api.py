"""Start with uvicorn api:app after training locally."""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

from retrieval import search


@asynccontextmanager
async def lifespan(app):
    path = Path("artifacts/search.joblib")
    if not path.is_file():
        raise RuntimeError("Run python retrieval.py before starting the API.")
    # Never deserialize uploaded files. Load only the artifact built by this project.
    app.state.bundle = joblib.load(path)
    yield
    del app.state.bundle


app = FastAPI(title="Rank-Bench", version="1.0", lifespan=lifespan)


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    text: str = Field(min_length=1, max_length=1000, examples=["boundary layer separation on a swept wing"])
    k: int = Field(default=5, ge=1, le=20, strict=True)


@app.get("/health")
def health():
    return {"status": "ready", "project": app.title}


@app.post("/search")
def predict(query: Query):
    return search(app.state.bundle, query.text, query.k)
