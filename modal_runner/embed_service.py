"""Optional Modal Serverless `/embed` service (alternative or backup to Hugging Face Space).

Deploy on Modal:
    modal deploy modal_runner/embed_service.py

Then set `CLASSTWIN_EMBED_URL=<printed_endpoint_url>` on Render or locally.
"""

from __future__ import annotations

from typing import List

import modal
from pydantic import BaseModel, Field

app = modal.App("classtwin-math-embed-api")

MODEL_ID = "intfloat/multilingual-e5-small"


def download_model():
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(MODEL_ID)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("fastapi[standard]>=0.110.0", "sentence-transformers>=3.0.0", "torch>=2.2.0")
    .run_function(download_model)
)


class EmbedRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=256)
    prefix: str = Field(default="passage: ")


@app.cls(image=image, cpu=2.0, memory=2048, scaledown_window=300)
class MathEmbedService:
    @modal.enter()
    def load(self):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(MODEL_ID)

    @modal.fastapi_endpoint(method="POST", label="classtwin-embed")
    def embed(self, req: EmbedRequest):
        prefixed = [f"{req.prefix}{t.strip()}" if req.prefix else t.strip() for t in req.texts]
        vecs = self.model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
        return {
            "model_id": MODEL_ID,
            "dim": int(vecs.shape[1]),
            "embeddings": vecs.tolist(),
        }
