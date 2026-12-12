"""Hugging Face Space Microservice for ClassTwin Math Semantic Embeddings."""

import os
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

MODEL_ID = os.environ.get("EMBED_MODEL_ID", "intfloat/multilingual-e5-small")

app = FastAPI(
    title="ClassTwin Math Semantic Embedder",
    version="1.0.0",
)

model = SentenceTransformer(MODEL_ID)


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)
    prefix: str = Field(default="passage: ")


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_id": MODEL_ID,
        "dim": model.get_sentence_embedding_dimension(),
    }


@app.post("/embed")
def embed(req: EmbedRequest):
    prefixed = [f"{req.prefix}{t.strip()}" if req.prefix else t.strip() for t in req.texts]
    vectors = model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
    return {
        "model_id": MODEL_ID,
        "dim": int(vectors.shape[1]),
        "embeddings": vectors.tolist(),
    }
