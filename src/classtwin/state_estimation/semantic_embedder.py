"""Semantic text embedder for math skills and multiple-choice questions.

Supports three backends with automatic fallback:
1. Modal / Custom `/embed` service (`CLASSTWIN_EMBED_URL=https://...modal.run`)
2. Hugging Face Serverless Inference Router (`router.huggingface.co/hf-inference/...`)
   using `HF_TOKEN` (works on free HF accounts without needing HF PRO Spaces)
3. Deterministic bilingual math feature hashing (`hash_fallback`) when offline
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..utils.logging import get_logger

logger = get_logger("classtwin.state_estimation.semantic_embedder")

DEFAULT_EMBED_DIM = 384
DEFAULT_HF_ROUTER_URL = (
    "https://router.huggingface.co/hf-inference/models/"
    "intfloat/multilingual-e5-small/pipeline/feature-extraction"
)


def _load_local_dotenv() -> None:
    """Loads `.env` values into `os.environ` via setdefault without logging secrets."""
    env_path = Path(__file__).resolve().parent.parent.parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError:
        return


MATH_SYNONYM_MAP: Dict[str, str] = {
    "đại số": "algebra",
    "dai so": "algebra",
    "phương trình": "equation linear solve",
    "phuong trinh": "equation linear solve",
    "bậc nhất": "linear first degree",
    "bac nhat": "linear first degree",
    "bậc hai": "quadratic",
    "bac hai": "quadratic",
    "bất đẳng thức": "inequality",
    "bat dang thuc": "inequality",
    "biểu thức": "expression simplify",
    "bieu thuc": "expression simplify",
    "thu gọn": "simplify combine like terms",
    "phân phối": "distributive property",
    "phân số": "fraction",
    "phan so": "fraction",
    "tỷ lệ": "ratio proportion",
    "tỉ lệ": "ratio proportion",
    "phần trăm": "percent percentage",
    "phan tram": "percent percentage",
    "hình học": "geometry angle area perimeter",
    "hinh hoc": "geometry angle area perimeter",
    "tam giác": "triangle",
    "hàm số": "function slope graph",
    "ham so": "function slope graph",
    "đồ thị": "graph coordinate",
    "xác suất": "probability",
    "thống kê": "statistics mean median",
    "nghiệm": "solution root",
    "nghiem": "solution root",
    "hệ số": "coefficient",
    "số nguyên": "integer",
    "số thập phân": "decimal",
    "cộng": "addition add",
    "trừ": "subtraction subtract",
    "nhân": "multiplication multiply",
    "chia": "division divide",
}


def build_question_semantic_text(
    topic: str,
    prompt: str,
    options: Optional[Iterable[str]] = None,
    skills: Optional[Iterable[str]] = None,
) -> str:
    """Builds a canonical math text representation for embedding."""
    parts: List[str] = []
    if topic and str(topic).strip():
        parts.append(f"Topic: {str(topic).strip()}")
    clean_skills = [str(s).strip() for s in (skills or []) if str(s).strip()]
    if clean_skills:
        parts.append(f"Skills: {', '.join(clean_skills)}")
    if prompt and str(prompt).strip():
        parts.append(f"Question: {str(prompt).strip()}")
    clean_opts = [str(o).strip() for o in (options or []) if str(o).strip()]
    if clean_opts:
        parts.append(f"Options: {' | '.join(clean_opts)}")
    return " ; ".join(parts) if parts else "Math problem"


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-8, norms, 1.0)
    return (arr / norms).astype(np.float32)


def _expand_bilingual_math_tokens(text: str) -> List[str]:
    lowered = text.lower()
    expanded = [lowered]
    for vi_term, en_terms in MATH_SYNONYM_MAP.items():
        if vi_term in lowered:
            expanded.append(en_terms)
    joined = " ".join(expanded)
    tokens = re.findall(r"[a-z0-9àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ_+\-*/=<>%]+", joined)
    return tokens or ["math"]


def hash_embed_text(text: str, dim: int = DEFAULT_EMBED_DIM) -> np.ndarray:
    """Deterministic lightweight fallback embedding with math-token & char-3gram hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _expand_bilingual_math_tokens(text)
    for tok in tokens:
        idx = zlib.crc32(tok.encode("utf-8")) % dim
        sign = 1.0 if (zlib.adler32(tok.encode("utf-8")) % 2 == 0) else -1.0
        vec[idx] += sign * 1.5
        if len(tok) >= 3:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                gram = padded[i : i + 3]
                g_idx = zlib.crc32(gram.encode("utf-8")) % dim
                g_sign = 1.0 if (zlib.adler32(gram.encode("utf-8")) % 2 == 0) else -1.0
                vec[g_idx] += g_sign * 0.4
    return _normalize_rows(vec.reshape(1, -1))[0]


def _is_hf_inference_url(url: str) -> bool:
    lowered = url.lower()
    return "router.huggingface.co" in lowered or "api-inference.huggingface.co" in lowered


def _parse_hf_router_embeddings(body: Any, expected_count: int) -> Optional[np.ndarray]:
    if not isinstance(body, list) or len(body) != expected_count:
        return None
    arr = np.asarray(body, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    if arr.ndim == 2 and arr.shape[0] == expected_count and arr.shape[1] > 0:
        return arr
    return None


class SemanticEmbedder:
    """Hybrid embedding client targeting Modal `/embed` or HF Router with offline fallback."""

    def __init__(
        self,
        embed_url: Optional[str] = None,
        dim: int = DEFAULT_EMBED_DIM,
        timeout_s: float = 30.0,
        hf_token: Optional[str] = None,
    ):
        _load_local_dotenv()
        resolved_token = (hf_token or os.environ.get("HF_TOKEN") or "").strip()
        if embed_url is not None:
            raw_url = embed_url.strip()
        else:
            raw_url = (
                os.environ.get("CLASSTWIN_EMBED_URL")
                or os.environ.get("HF_EMBED_SPACE_URL")
                or (DEFAULT_HF_ROUTER_URL if resolved_token else "")
            ).strip()

        if raw_url and not _is_hf_inference_url(raw_url) and ".modal.run" not in raw_url.lower():
            if not raw_url.rstrip("/").endswith("/embed"):
                raw_url = raw_url.rstrip("/") + "/embed"

        self.embed_url = raw_url
        self.dim = int(dim)
        self.timeout_s = float(timeout_s)
        self.hf_token = resolved_token
        self.last_provider = "hash_fallback"
        self.last_error: Optional[str] = None

    def embed_texts(
        self,
        texts: List[str],
        prefix: str = "passage: ",
        allow_remote: bool = True,
    ) -> Tuple[np.ndarray, str]:
        """Returns `(embeddings [N, dim], provider)` with automatic fallback."""
        clean_texts = [str(t or "").strip() or "Math problem" for t in texts]
        if not clean_texts:
            return np.zeros((0, self.dim), dtype=np.float32), "empty"

        if allow_remote and self.embed_url:
            try:
                is_hf_router = _is_hf_inference_url(self.embed_url)
                if is_hf_router:
                    prefixed = [f"{prefix}{t}" if prefix else t for t in clean_texts]
                    req_body = {"inputs": prefixed}
                else:
                    req_body = {"texts": clean_texts, "prefix": prefix}

                payload = json.dumps(req_body).encode("utf-8")
                headers: Dict[str, str] = {"Content-Type": "application/json"}
                if self.hf_token:
                    headers["Authorization"] = f"Bearer {self.hf_token}"
                req = urllib.request.Request(
                    self.embed_url,
                    data=payload,
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    body = json.loads(resp.read().decode("utf-8"))

                arr: Optional[np.ndarray] = None
                if is_hf_router:
                    arr = _parse_hf_router_embeddings(body, len(clean_texts))
                elif isinstance(body, dict) and isinstance(body.get("embeddings"), list):
                    candidate = np.asarray(body["embeddings"], dtype=np.float32)
                    if candidate.ndim == 2 and candidate.shape[0] == len(clean_texts) and candidate.shape[1] > 0:
                        arr = candidate

                if arr is not None:
                    if arr.shape[1] != self.dim:
                        arr = _fit_embedding_dim(arr, self.dim)
                    arr = _normalize_rows(arr)
                    provider = "hf_inference_api" if is_hf_router else "remote_embed_service"
                    self.last_provider = provider
                    self.last_error = None
                    return arr, provider
            except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
                self.last_error = str(exc)
                logger.warning(f"Remote embedding service unavailable ({self.embed_url}): {exc}. Using local fallback.")

        fallback = np.vstack([hash_embed_text(t, dim=self.dim) for t in clean_texts]).astype(np.float32)
        self.last_provider = "hash_fallback"
        return fallback, "hash_fallback"

    def embed_one(self, text: str, prefix: str = "passage: ", allow_remote: bool = True) -> Tuple[np.ndarray, str]:
        vecs, provider = self.embed_texts([text], prefix=prefix, allow_remote=allow_remote)
        return vecs[0], provider

    def status(self) -> Dict[str, Any]:
        mode = (
            "hf_inference_api"
            if self.embed_url and _is_hf_inference_url(self.embed_url)
            else ("remote_embed_service" if self.embed_url else "hash_fallback")
        )
        return {
            "remote_configured": bool(self.embed_url),
            "mode": mode,
            "embed_url": self.embed_url or None,
            "dim": self.dim,
            "last_provider": self.last_provider,
            "last_error": self.last_error,
        }


def _fit_embedding_dim(arr: np.ndarray, target_dim: int) -> np.ndarray:
    cur_dim = arr.shape[1]
    if cur_dim == target_dim:
        return arr
    if cur_dim > target_dim:
        return arr[:, :target_dim]
    pad = np.zeros((arr.shape[0], target_dim - cur_dim), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=1)
