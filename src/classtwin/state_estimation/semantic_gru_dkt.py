"""Semantic GRU Deep Knowledge Tracing (Option A: Math Skills + MCQ Text).

Replaces discrete `nn.Embedding(num_questions)` lookup tables with a continuous
semantic projection over question/skill embeddings, correctness-modulated input
interactions, and a bilinear + intrinsic-difficulty zero-shot decoder.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


class SemanticGRUDKT(nn.Module):
    """Text-embedding-driven GRU Knowledge Tracing with bilinear zero-shot decoder."""

    def __init__(
        self,
        d_emb: int = 384,
        d_model: int = 96,
        d_hidden: int = 128,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.d_emb = int(d_emb)
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden)
        self.num_layers = int(num_layers)

        self.q_proj = nn.Sequential(
            nn.Linear(self.d_emb, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.elapsed_proj = nn.Linear(1, max(8, self.d_model // 2))
        # Input: [q_feat (d_model), polarity-modulated q_feat (d_model), response (1), elapsed (d_model//2)]
        in_dim = (2 * self.d_model) + 1 + max(8, self.d_model // 2)

        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=self.d_hidden,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.state_norm = nn.LayerNorm(self.d_hidden)
        self.state_proj = nn.Linear(self.d_hidden, self.d_model)
        self.target_proj = nn.Linear(self.d_emb, self.d_model)
        self.target_diff_proj = nn.Linear(self.d_emb, 1)
        self.out_bias = nn.Parameter(torch.zeros(1))

    def encode_step_inputs(
        self,
        q_embs: torch.Tensor,
        responses: torch.Tensor,
        elapsed_logs: torch.Tensor,
    ) -> torch.Tensor:
        q_feat = self.q_proj(q_embs)
        resp_feat = responses.unsqueeze(-1)
        signed_resp = (2.0 * resp_feat) - 1.0
        modulated_feat = q_feat * signed_resp
        el_feat = self.elapsed_proj(elapsed_logs.unsqueeze(-1))
        return torch.cat([q_feat, modulated_feat, resp_feat, el_feat], dim=-1)

    def score_targets(self, h_seq: torch.Tensor, target_embs: torch.Tensor) -> torch.Tensor:
        """Scores target question embeddings from hidden states + semantic difficulty bias."""
        h_norm = self.state_norm(h_seq)
        h_proj = self.state_proj(h_norm)
        t_proj = self.target_proj(target_embs)
        t_bias = self.target_diff_proj(target_embs).squeeze(-1)
        scale = 1.0 / math.sqrt(float(self.d_model))
        if h_proj.ndim == 2 and t_proj.ndim == 2 and h_proj.shape[0] == 1:
            return (torch.matmul(h_proj, t_proj.t()).squeeze(0) * scale) + t_bias + self.out_bias
        return ((h_proj * t_proj).sum(dim=-1) * scale) + t_bias + self.out_bias

    def forward(
        self,
        q_embs: torch.Tensor,
        responses: torch.Tensor,
        elapsed_logs: torch.Tensor,
        target_embs: Optional[torch.Tensor] = None,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.encode_step_inputs(q_embs, responses, elapsed_logs)
        gru_out, last_hidden = self.gru(x, hidden_state)
        gru_out = self.dropout(gru_out)
        targets = q_embs if target_embs is None else target_embs
        logits = self.score_targets(gru_out, targets)
        return logits, last_hidden

    def predict_probs(
        self,
        hidden_state: torch.Tensor,
        candidate_embs: Union[torch.Tensor, np.ndarray],
    ) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            if not isinstance(candidate_embs, torch.Tensor):
                candidate_embs = torch.as_tensor(candidate_embs, dtype=torch.float32, device=hidden_state.device)
            if candidate_embs.ndim == 1:
                candidate_embs = candidate_embs.unsqueeze(0)
            h_last = hidden_state[-1] if hidden_state.ndim == 3 else hidden_state
            if h_last.ndim == 1:
                h_last = h_last.unsqueeze(0)
            logits = self.score_targets(h_last, candidate_embs)
            return torch.sigmoid(logits)

    def step_single(
        self,
        q_emb: Union[np.ndarray, torch.Tensor],
        response: float,
        elapsed_ms: float,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[float, torch.Tensor]:
        """Advances one interaction step on CPU/GPU for real-time LMS inference."""
        self.eval()
        with torch.no_grad():
            if hidden_state is None:
                device = next(self.parameters()).device
                hidden_state = torch.zeros((self.num_layers, 1, self.d_hidden), dtype=torch.float32, device=device)
            q_tensor = torch.as_tensor(q_emb, dtype=torch.float32, device=hidden_state.device).view(1, 1, self.d_emb)
            resp_tensor = torch.tensor([[float(response)]], dtype=torch.float32, device=hidden_state.device)
            el_tensor = torch.tensor(
                [[math.log1p(max(0.0, float(elapsed_ms)))]],
                dtype=torch.float32,
                device=hidden_state.device,
            )
            logits, next_hidden = self.forward(q_tensor, resp_tensor, el_tensor, q_tensor, hidden_state)
            prob = float(torch.sigmoid(logits.squeeze()).item())
            return prob, next_hidden


def compute_semantic_probe_mastery(
    model: SemanticGRUDKT,
    hidden_state: torch.Tensor,
    probe_embs: Union[np.ndarray, torch.Tensor, List[List[float]]],
    n_observed: int = 0,
) -> Tuple[float, float]:
    """Computes Algorithm-1 probe mastery over arbitrary question/skill embeddings."""
    arr = np.asarray(probe_embs, dtype=np.float32)
    if arr.size == 0:
        return 0.5, 1.0
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    probs = model.predict_probs(hidden_state, arr).cpu().numpy()
    mastery = float(np.mean(probs))
    sample_uncertainty = 1.0 / float(np.sqrt(1.0 + max(0, n_observed)))
    probe_variance = float(np.var(probs))
    return mastery, float(sample_uncertainty + probe_variance)


def save_semantic_gru_dkt(
    model: SemanticGRUDKT,
    checkpoint_path: Path,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "state_dict": model.state_dict(),
        "config": {
            "d_emb": model.d_emb,
            "d_model": model.d_model,
            "d_hidden": model.d_hidden,
            "num_layers": model.num_layers,
        },
    }
    if extra_meta:
        payload["metadata"] = extra_meta
    torch.save(payload, path)
    return path


def load_semantic_gru_dkt_checkpoint(checkpoint_path: Path) -> Optional[SemanticGRUDKT]:
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid SemanticGRUDKT checkpoint at {path}")
    cfg = payload.get("config") or {}
    model = SemanticGRUDKT(
        d_emb=int(cfg.get("d_emb", 384)),
        d_model=int(cfg.get("d_model", 96)),
        d_hidden=int(cfg.get("d_hidden", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=0.0,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
