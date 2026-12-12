"""Centralized checkpoint directory & fallback resolution for ClassTwin models.

Maintains two clean tracks under `output/models/`:
- `semantic_gru/` (Primary / Default for Digital Twin):
  `semantic_gru_dkt.pt`, `cql_policy.pt`, `irl_cql_policy.pt`, `latent_reward_net.pt`
- `gru_standard/` (Fallback / Legacy EdNet track):
  `gru_dkt.pt`, `cql_policy.pt`, `irl_cql_policy.pt`, `latent_reward_net.pt`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

TRACK_SEMANTIC = "semantic_gru"
TRACK_STANDARD = "gru_standard"


def get_track_models_dir(output_dir: Path, track: str) -> Path:
    return Path(output_dir) / "models" / track


def resolve_model_file(
    models_root: Path,
    track: str,
    filename: str,
    allow_legacy_flat: bool = True,
) -> Optional[Path]:
    models_root = Path(models_root)
    candidate = models_root / track / filename
    if candidate.exists():
        return candidate
    if allow_legacy_flat:
        legacy = models_root / filename
        if legacy.exists():
            return legacy
    return None


def resolve_twin_model_bundle(models_root: Path) -> Dict[str, Any]:
    """Resolves active Digital Twin checkpoints preferring `semantic_gru/` with `gru_standard/` fallback."""
    models_root = Path(models_root)

    sem_dkt = resolve_model_file(models_root, TRACK_SEMANTIC, "semantic_gru_dkt.pt")
    std_dkt = resolve_model_file(models_root, TRACK_STANDARD, "gru_dkt.pt")

    sem_cql = resolve_model_file(models_root, TRACK_SEMANTIC, "cql_policy.pt", allow_legacy_flat=False)
    sem_irl = resolve_model_file(models_root, TRACK_SEMANTIC, "irl_cql_policy.pt", allow_legacy_flat=False)
    sem_rew = resolve_model_file(models_root, TRACK_SEMANTIC, "latent_reward_net.pt", allow_legacy_flat=False)

    std_cql = resolve_model_file(models_root, TRACK_STANDARD, "cql_policy.pt", allow_legacy_flat=True)
    std_irl = resolve_model_file(models_root, TRACK_STANDARD, "irl_cql_policy.pt", allow_legacy_flat=True)
    std_rew = resolve_model_file(models_root, TRACK_STANDARD, "latent_reward_net.pt", allow_legacy_flat=True)

    has_sem_rl = sem_dkt is not None and (sem_cql is not None or sem_irl is not None)
    has_std_rl = std_cql is not None or std_irl is not None

    if has_sem_rl:
        active_cql = sem_cql
        active_irl = sem_irl
        active_rew = sem_rew
        rl_track = TRACK_SEMANTIC
        rl_is_fallback = False
    elif has_std_rl:
        active_cql = std_cql
        active_irl = std_irl
        active_rew = std_rew
        rl_track = TRACK_STANDARD
        rl_is_fallback = sem_dkt is not None
    else:
        active_cql = None
        active_irl = None
        active_rew = None
        rl_track = "none"
        rl_is_fallback = False

    if sem_dkt is not None:
        primary_dkt_track = TRACK_SEMANTIC
    elif std_dkt is not None:
        primary_dkt_track = TRACK_STANDARD
    else:
        primary_dkt_track = "none"

    return {
        "semantic_gru_dkt": sem_dkt,
        "gru_dkt": std_dkt,
        "cql_policy": active_cql,
        "irl_cql_policy": active_irl,
        "latent_reward_net": active_rew,
        "primary_dkt_track": primary_dkt_track,
        "rl_track": rl_track,
        "rl_is_fallback": rl_is_fallback,
        "semantic_rl_ready": has_sem_rl,
        "standard_rl_ready": has_std_rl,
    }
