from concurrent.futures import Future, ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, status
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from pathlib import Path
from datetime import datetime, timezone
import json
import threading
import time
import zlib
from uuid import uuid4
import numpy as np

from .state_store import ClassroomStateStore
from .course_store import CourseStore
from .engine import DecisionSupportEngine
from ..data.telemetry_state import build_state_snapshot
from ..twin.classroom_env import ClassroomDigitalTwinEnv
from ..twin.scenarios import counterfactual_twin_rollout

app = FastAPI(
    title="ClassTwin REST API",
    description="Online Decision Support System for Educators • SCIC 2026",
    version="1.0.0"
)

import torch
from ..policies.cql import DiscreteCQL
from ..policies.action_space import PEDAGOGICAL_ACTIONS
from ..state_estimation.gru_dkt import GRUDKT, load_gru_dkt_checkpoint
from ..state_estimation.probe_mastery import compute_probe_mastery
from ..state_estimation.semantic_embedder import SemanticEmbedder, build_question_semantic_text
from ..state_estimation.semantic_gru_dkt import (
    SemanticGRUDKT,
    compute_semantic_probe_mastery,
    load_semantic_gru_dkt_checkpoint,
)
from ..utils.logging import get_logger
from ..utils.model_paths import resolve_twin_model_bundle

logger = get_logger("classtwin.inference.api")

# GRU updates are sequential, while grading can continue on request threads.
_answer_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer-inference")
_answer_jobs: dict[str, Future] = {}
_answer_jobs_lock = threading.Lock()
_ANSWER_RESULT_LIMIT = 1024
_state_sync_lock = threading.RLock()
_event_log_lock = threading.Lock()
_slot_claim_lock = threading.Lock()
_claimed_slots: Dict[str, Dict[str, float]] = {}
_last_step_ts: Dict[str, float] = {}

repo_root = Path(__file__).resolve().parent.parent.parent.parent

# Global singleton runtime state
store = ClassroomStateStore()
course_store = CourseStore(repo_root / "data" / "classtwin_demo.sqlite3")
DEFAULT_PROBE_INDICES = list(range(100, 130))

vocab_path = repo_root / "output" / "artifacts" / "vocab.json"
_QUESTION_VOCAB: Dict[str, int] = {}
if vocab_path.exists():
    try:
        _QUESTION_VOCAB = json.loads(vocab_path.read_text(encoding="utf-8"))
    except Exception:
        _QUESTION_VOCAB = {}

models_root = repo_root / "output" / "models"
_model_bundle = resolve_twin_model_bundle(models_root)

# Load trained GRU-DKT Model (gru_standard track / fallback) if exists
dkt_model_path = _model_bundle["gru_dkt"] or (models_root / "gru_standard" / "gru_dkt.pt")
dkt_inst = None
if dkt_model_path and dkt_model_path.exists():
    try:
        dkt_inst = load_gru_dkt_checkpoint(dkt_model_path)
    except Exception as exc:
        logger.warning(f"Could not load GRUDKT from {dkt_model_path}: {exc}")
        dkt_inst = None

# Load trained Semantic-GRU-DKT Model (semantic_gru primary track) if exists
semantic_dkt_model_path = _model_bundle["semantic_gru_dkt"] or (models_root / "semantic_gru" / "semantic_gru_dkt.pt")
semantic_dkt_inst: Optional[SemanticGRUDKT] = None
if semantic_dkt_model_path and semantic_dkt_model_path.exists():
    try:
        semantic_dkt_inst = load_semantic_gru_dkt_checkpoint(semantic_dkt_model_path)
    except Exception as exc:
        logger.warning(f"Could not load SemanticGRUDKT from {semantic_dkt_model_path}: {exc}")
        semantic_dkt_inst = None

semantic_embedder = SemanticEmbedder(dim=semantic_dkt_inst.d_emb if semantic_dkt_inst is not None else 384)

# Load trained CQL Policy (Explicit Reward): prefer semantic_gru/, fallback to gru_standard/
cql_model_path = _model_bundle["cql_policy"] or (models_root / "gru_standard" / "cql_policy.pt")
cql_inst = None
if cql_model_path and cql_model_path.exists():
    try:
        sd = torch.load(cql_model_path, map_location="cpu")
        in_dim = sd["net.0.weight"].shape[1] if "net.0.weight" in sd else 12
        cql_inst = DiscreteCQL(d_state=in_dim, num_actions=len(PEDAGOGICAL_ACTIONS), d_hidden=128)
        cql_inst.q_net.load_state_dict(sd)
        cql_inst.q_net.eval()
    except Exception as exc:
        logger.warning(f"Could not load CQL policy from {cql_model_path}: {exc}")
        cql_inst = None

# Load trained IRL-CQL Policy (Latent MaxEnt Reward): prefer semantic_gru/, fallback to gru_standard/
irl_model_path = _model_bundle["irl_cql_policy"] or (models_root / "gru_standard" / "irl_cql_policy.pt")
irl_inst = None
if irl_model_path and irl_model_path.exists():
    try:
        sd_irl = torch.load(irl_model_path, map_location="cpu")
        in_dim_irl = sd_irl["net.0.weight"].shape[1] if "net.0.weight" in sd_irl else 12
        irl_inst = DiscreteCQL(d_state=in_dim_irl, num_actions=len(PEDAGOGICAL_ACTIONS), d_hidden=128)
        irl_inst.q_net.load_state_dict(sd_irl)
        irl_inst.q_net.eval()
    except Exception as exc:
        logger.warning(f"Could not load IRL-CQL policy from {irl_model_path}: {exc}")
        irl_inst = None

_active_rl_track: str = str(_model_bundle["rl_track"])
_rl_is_fallback: bool = bool(_model_bundle["rl_is_fallback"])
logger.info(
    f"Model bundle loaded | dkt_track={_model_bundle['primary_dkt_track']} "
    f"| rl_track={_active_rl_track} | rl_fallback={_rl_is_fallback} "
    f"| sem_dkt={semantic_dkt_inst is not None} | std_dkt={dkt_inst is not None} "
    f"| cql={cql_inst is not None} | irl={irl_inst is not None}"
)

engine = DecisionSupportEngine(
    state_store=store,
    cql_policy=cql_inst,
    irl_policy=irl_inst,
    dkt_active=(dkt_inst is not None or semantic_dkt_inst is not None),
)
demo_envs: Dict[str, ClassroomDigitalTwinEnv] = {}


def _safe_nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def _reshape_dkt_hidden(raw_hidden: Any, model: GRUDKT) -> torch.Tensor:
    n_layers = getattr(model, "num_layers", getattr(getattr(model, "gru", None), "num_layers", 1))
    d_hid = model.d_hidden
    arr = np.asarray(raw_hidden, dtype=np.float32)
    if arr.size == n_layers * d_hid:
        return torch.from_numpy(arr.reshape(n_layers, 1, d_hid))
    if arr.size == d_hid:
        base = torch.from_numpy(arr.reshape(1, 1, d_hid))
        return base.repeat(n_layers, 1, 1) if n_layers > 1 else base
    return torch.zeros((n_layers, 1, d_hid), dtype=torch.float32)


def _resolve_dkt_question_idx(question_id: Any, model: GRUDKT) -> int:
    raw = str(question_id or "0")
    if raw in _QUESTION_VOCAB:
        idx = int(_QUESTION_VOCAB[raw])
        if 1 <= idx <= model.num_questions:
            return idx
    digits = raw.lstrip("qQ")
    if digits.isdigit():
        idx = int(digits)
        if 1 <= idx <= model.num_questions:
            return idx
    return 1 + (zlib.crc32(raw.encode("utf-8")) % max(1, model.num_questions))


def _ensure_question_embedding(question: Dict[str, Any], allow_remote: bool = True) -> np.ndarray:
    existing = question.get("embedding")
    if isinstance(existing, list) and len(existing) == semantic_embedder.dim:
        return np.asarray(existing, dtype=np.float32)
    text = build_question_semantic_text(
        topic=str(question.get("topic") or ""),
        prompt=str(question.get("prompt") or ""),
        options=question.get("options"),
        skills=question.get("skills"),
    )
    vec, provider = semantic_embedder.embed_one(text, prefix="passage: ", allow_remote=allow_remote)
    # Persist only real remote embeddings (or offline-only embeddings when no remote URL is set)
    # so a transient cold-start fallback doesn't permanently shadow the real Modal embedding.
    if question.get("id") and (provider != "hash_fallback" or not semantic_embedder.embed_url):
        course_store.update_question_embedding(str(question["id"]), vec.tolist())
    return vec


def _resolve_semantic_question_and_probes(
    class_id: str,
    event: Dict[str, Any],
    allow_remote: bool = True,
) -> tuple[Optional[np.ndarray], List[np.ndarray]]:
    q_id = event.get("question_id")
    q_row = course_store.get_question(str(q_id), include_embedding=True) if q_id else None
    q_emb: Optional[np.ndarray] = None
    if q_row is not None:
        q_emb = _ensure_question_embedding(q_row, allow_remote=allow_remote)
    elif event.get("question_text") or event.get("skills"):
        text = build_question_semantic_text(
            topic=str(event.get("topic") or "Toán học"),
            prompt=str(event.get("question_text") or ""),
            skills=event.get("skills"),
        )
        q_emb, _ = semantic_embedder.embed_one(text, prefix="passage: ", allow_remote=allow_remote)

    if q_emb is None:
        return None, []

    probe_embs: List[np.ndarray] = []
    active = course_store.get_active_assignment(class_id, include_answers=False, include_embeddings=True)
    if active and active.get("questions"):
        for q_item in active["questions"]:
            probe_embs.append(_ensure_question_embedding(q_item, allow_remote=allow_remote))
    if not probe_embs:
        probe_embs.append(q_emb)
    return q_emb, probe_embs


def _build_event_state_snapshot(
    class_id: str,
    event: Dict[str, Any],
    student_mastery: float,
) -> Dict[str, Any]:
    summary = store.get_class_summary(class_id)
    mastery_values = [student["mastery"] for student in store.get_students(class_id)]
    hints = _safe_nonnegative_int(event.get("hints_used"))
    response_ms = _safe_nonnegative_int(event.get("response_ms"))
    first_click_ms = event.get("first_click_ms")
    event_telemetry: Dict[str, Any] = {}
    derived_features: Dict[str, Any] = {
        "mean_mastery": summary["mean_mastery"],
        "q25_mastery": summary["q25_mastery"],
        "q75_mastery": summary["q75_mastery"],
        "var_mastery": float(np.var(mastery_values)) if mastery_values else 0.0,
        "rho_weak": float(np.mean(np.asarray(mastery_values) < 0.4)) if mastery_values else 0.0,
        "hint_request_intensity": min(1.0, hints / 3.0),
        "step_latency_norm": min(
            1.0,
            _safe_nonnegative_int(first_click_ms if first_click_ms is not None else response_ms) / 60000.0,
        ),
    }
    source_details: Dict[str, str] = {
        "mean_mastery": "observed learners' current mastery estimates in this class",
        "q25_mastery": "25th percentile of observed learners' current mastery estimates",
        "q75_mastery": "75th percentile of observed learners' current mastery estimates",
        "var_mastery": "variance of observed learners' current mastery estimates",
        "rho_weak": "share of observed learners with mastery below 0.40",
        "hint_request_intensity": "hints_used / 3, clipped to [0, 1]",
        "step_latency_norm": (
            "event.first_click_ms / 60000, clipped to [0, 1]"
            if first_click_ms is not None
            else "event.response_ms / 60000, clipped to [0, 1]; first-click unavailable, using response-time proxy"
        ),
    }
    video_val = event.get("video_progress") if event.get("video_progress") is not None else event.get("video_ratio")
    if video_val is not None:
        event_telemetry["video_engagement_ratio"] = float(video_val)
        source_details["video_engagement_ratio"] = "event.video_progress from client media tracker"
    if event.get("focus_ratio") is not None:
        event_telemetry["mean_attention"] = float(event["focus_ratio"])
        source_details["mean_attention"] = "event.focus_ratio from window focus/visibility tracker"
    fatigue_val = event.get("session_fatigue_estimate") if event.get("session_fatigue_estimate") is not None else event.get("fatigue")
    if fatigue_val is not None:
        event_telemetry["session_fatigue_rate"] = float(fatigue_val)
        source_details["session_fatigue_rate"] = "event.session_fatigue_estimate from client session tracker"
    for aff_key in ("prob_frustrated", "prob_confused", "prob_concentrating", "prob_bored"):
        if event.get(aff_key) is not None:
            derived_features[aff_key] = float(event[aff_key])
            source_details[aff_key] = f"Baker-Ryan cursor/dwell heuristic ({aff_key})"
    if event.get("step_error_rate") is not None:
        derived_features["step_error_rate"] = float(event["step_error_rate"])
        source_details["step_error_rate"] = "Bridge to Algebra step transaction tracker (event.step_error_rate)"

    # Group 7: OULAD VLE clickstream & submission regularity from LMS session
    if event.get("vle_clicks") is not None:
        vle_rate = min(1.0, _safe_nonnegative_int(event.get("vle_clicks")) / 10.0)
        event_telemetry["lms_vle_activity_rate"] = vle_rate
        source_details["lms_vle_activity_rate"] = "OULAD-aligned VLE clickstream intensity (vle_clicks / 10)"
        total_q = _safe_nonnegative_int(event.get("total_questions"))
        completed_q = _safe_nonnegative_int(event.get("completed_questions"))
        if total_q > 0:
            sub_reg = min(1.0, 0.55 * (completed_q / total_q) + 0.45 * student_mastery)
            derived_features["lms_submission_regularity"] = sub_reg
            source_details["lms_submission_regularity"] = "OULAD-aligned assignment completion & mastery score"
        bored_val = float(event.get("prob_bored") or 0.15)
        fat_val = float(fatigue_val if fatigue_val is not None else 0.15)
        dropout_risk = float(np.clip(0.55 * (1.0 - student_mastery) + 0.25 * fat_val + 0.20 * bored_val, 0.05, 0.95))
        derived_features["lms_risk_at_dropout"] = dropout_risk
        source_details["lms_risk_at_dropout"] = "OULAD-aligned short-session attrition risk from mastery, fatigue & boredom"

    return build_state_snapshot(
        telemetry=event_telemetry,
        derived_features=derived_features,
        source_details=source_details,
    )


def _apply_quiz_answer_to_student(
    class_id: str,
    student_id: str,
    event: Dict[str, Any],
    build_snapshot: bool = False,
    allow_remote_embed: bool = True,
) -> Dict[str, Any]:
    curr = store.get_or_create_student_state(class_id, student_id)
    prev_m = float(curr.get("mastery_estimate", 0.5))
    hints = _safe_nonnegative_int(event.get("hints_used"))
    response_ms = _safe_nonnegative_int(event.get("response_ms"))
    attempts = max(1, _safe_nonnegative_int(event.get("attempts") or 1))
    is_correct = bool(event["is_correct"])

    confidence = max(0.35, 1.0 - min(hints, 3) * 0.15 - min(attempts - 1, 2) * 0.08)
    if response_ms > 90000:
        confidence *= 0.8

    new_hidden = curr["hidden"]
    new_semantic_hidden = curr.get("semantic_hidden")
    probe_m = float(curr.get("probe_mastery", prev_m))
    probe_unc = float(curr.get("uncertainty", 1.0))
    dkt_used = False
    semantic_used = False

    if semantic_dkt_inst is not None:
        q_emb, probe_embs = _resolve_semantic_question_and_probes(class_id, event, allow_remote=allow_remote_embed)
        if q_emb is not None and probe_embs:
            raw_sem = curr.get("semantic_hidden")
            if raw_sem is not None:
                sem_vec = np.asarray(raw_sem, dtype=np.float32)
                sem_t = torch.from_numpy(sem_vec).view(semantic_dkt_inst.num_layers, 1, semantic_dkt_inst.d_hidden)
            else:
                sem_t = torch.zeros((semantic_dkt_inst.num_layers, 1, semantic_dkt_inst.d_hidden), dtype=torch.float32)

            n_obs_curr = int(curr.get("n_obs", 0))
            prev_probe_m, _ = compute_semantic_probe_mastery(
                semantic_dkt_inst, sem_t, probe_embs, n_observed=n_obs_curr
            )
            _, next_sem_t = semantic_dkt_inst.step_single(
                q_emb=q_emb,
                response=1.0 if is_correct else 0.0,
                elapsed_ms=float(max(100, response_ms)),
                hidden_state=sem_t,
            )
            probe_m, probe_unc = compute_semantic_probe_mastery(
                semantic_dkt_inst, next_sem_t, probe_embs, n_observed=n_obs_curr + 1
            )
            probe_delta = probe_m - prev_probe_m
            new_semantic_hidden = next_sem_t.detach().cpu().numpy().astype(np.float32)
            semantic_used = True
            dkt_used = True
            step_delta = (0.04 * confidence + max(0.0, probe_delta)) if is_correct else (-0.045 + min(0.0, probe_delta))
            new_m = min(1.0, max(0.0, prev_m + step_delta))

    if not semantic_used and dkt_inst is not None:
        hidden_t = _reshape_dkt_hidden(curr["hidden"], dkt_inst)
        prev_probe_m, _ = compute_probe_mastery(
            dkt_inst, hidden_t, DEFAULT_PROBE_INDICES, n_observed=int(curr.get("n_obs", 0))
        )
        q_idx = _resolve_dkt_question_idx(event.get("question_id"), dkt_inst)
        _, next_hidden = dkt_inst.step_single(
            q_idx=q_idx,
            response=1.0 if is_correct else 0.0,
            elapsed_ms=float(max(100, response_ms)),
            hidden_state=hidden_t,
        )
        probe_m, probe_unc = compute_probe_mastery(
            dkt_inst, next_hidden, DEFAULT_PROBE_INDICES, n_observed=int(curr.get("n_obs", 0)) + 1
        )
        probe_delta = probe_m - prev_probe_m
        new_hidden = next_hidden[:, 0, :].detach().cpu().numpy().astype(np.float32)
        dkt_used = True
        step_delta = (0.04 * confidence + max(0.0, probe_delta)) if is_correct else (-0.045 + min(0.0, probe_delta))
        new_m = min(1.0, max(0.0, prev_m + step_delta))
    elif not semantic_used:
        delta = 0.05 * confidence if is_correct else -0.05
        new_m = min(1.0, max(0.0, prev_m + delta))

    store.update_student_state(
        class_id=class_id,
        student_id=student_id,
        hidden=new_hidden,
        ts_ms=_safe_nonnegative_int(event.get("event_ts_ms")),
        mastery=new_m,
        probe_mastery=round(float(probe_m), 4),
        uncertainty=round(float(probe_unc), 4),
        dkt_active=dkt_used,
        semantic_hidden=new_semantic_hidden,
        semantic_active=semantic_used,
    )

    if build_snapshot:
        event["state_snapshot"] = _build_event_state_snapshot(class_id, event, new_m)

    if semantic_used:
        event["semantic_active"] = True
        event["embed_provider"] = semantic_embedder.last_provider

    return {
        "prev_mastery": prev_m,
        "new_mastery": new_m,
        "probe_mastery": round(float(probe_m), 4),
        "uncertainty": round(float(probe_unc), 4),
        "dkt_active": dkt_used,
        "semantic_active": semantic_used,
        "embed_provider": semantic_embedder.last_provider if semantic_used else None,
    }


def _sync_event_to_demo_env(class_id: str, student_id: str, event: Dict[str, Any], update_info: Dict[str, Any]) -> None:
    with _state_sync_lock:
        env = demo_envs.get(class_id)
        if env is None:
            return
        for learner in env.students:
            if learner.student_id != student_id:
                continue
            learner.mastery = float(update_info["new_mastery"])
            learner.uncertainty = float(update_info["uncertainty"])
            learner.n_observed += 1
            state_entry = store.get_or_create_student_state(class_id, student_id)
            if dkt_inst is not None:
                learner.hidden_state = _reshape_dkt_hidden(state_entry["hidden"], dkt_inst)
            else:
                hidden_arr = np.asarray(state_entry["hidden"], dtype=np.float32).reshape(-1)
                if hidden_arr.shape[0] == 128:
                    learner.hidden_state = torch.from_numpy(hidden_arr).view(1, 1, 128)
            raw_sem = state_entry.get("semantic_hidden") if hasattr(store, "get_or_create_student_state") else None
            if raw_sem is not None and semantic_dkt_inst is not None:
                learner.semantic_hidden_state = torch.from_numpy(np.asarray(raw_sem, dtype=np.float32)).view(
                    semantic_dkt_inst.num_layers, 1, semantic_dkt_inst.d_hidden
                )
            if "is_correct" in event:
                err_rate = event.get("step_error_rate")
                learner.step_error_rate = float(err_rate) if err_rate is not None else (0.0 if bool(event["is_correct"]) else 1.0)
            if event.get("hints_used") is not None:
                learner.hint_request_intensity = min(1.0, _safe_nonnegative_int(event.get("hints_used")) / 3.0)
            latency_ms = event.get("first_click_ms") if event.get("first_click_ms") is not None else event.get("response_ms")
            if latency_ms is not None:
                learner.step_latency_norm = min(1.0, _safe_nonnegative_int(latency_ms) / 60000.0)
            if event.get("focus_ratio") is not None:
                learner.attention = float(np.clip(float(event["focus_ratio"]), 0.0, 1.0))
            fatigue_val = event.get("session_fatigue_estimate") if event.get("session_fatigue_estimate") is not None else event.get("fatigue")
            if fatigue_val is not None:
                learner.fatigue = float(np.clip(float(fatigue_val), 0.0, 1.0))
            for raw_key, aff_key in (
                ("prob_frustrated", "frustrated"),
                ("prob_confused", "confused"),
                ("prob_concentrating", "concentrating"),
                ("prob_bored", "bored"),
            ):
                if event.get(raw_key) is not None:
                    learner.affect_probs[aff_key] = float(np.clip(float(event[raw_key]), 0.01, 0.99))
            if event.get("step_error_rate") is not None:
                learner.step_error_rate = float(np.clip(float(event["step_error_rate"]), 0.0, 1.0))
            if event.get("vle_clicks") is not None:
                vle_rate = min(1.0, _safe_nonnegative_int(event.get("vle_clicks")) / 10.0)
                env.oulad_priors["vle_click_intensity"] = float(0.7 * env.oulad_priors.get("vle_click_intensity", 0.372) + 0.3 * vle_rate)
                total_q = _safe_nonnegative_int(event.get("total_questions"))
                completed_q = _safe_nonnegative_int(event.get("completed_questions"))
                if total_q > 0:
                    sub_reg = min(1.0, 0.55 * (completed_q / total_q) + 0.45 * learner.mastery)
                    env.oulad_priors["submission_regularity"] = float(0.7 * env.oulad_priors.get("submission_regularity", 0.842) + 0.3 * sub_reg)
            break


def restore_learning_state() -> None:
    """Load the bundled synthetic class, then replay locally collected events."""
    demo_events = repo_root / "data" / "demo_class" / "class_scic_01" / "events.jsonl"
    event_log = repo_root / "data" / "demo_results" / "learning_events.jsonl"
    demo_roster_ids = {row.get("id") for row in get_demo_roster("class_scic_01") if row.get("id")}
    for source_path in (demo_events, event_log):
        if not source_path.exists():
            continue
        try:
            with source_path.open("r", encoding="utf-8") as source:
                for line in source:
                    try:
                        event = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    student_id = event.get("student_id")
                    if not student_id:
                        continue
                    class_id = event.get("class_id", "default_class")
                    if class_id == "class_scic_01" and demo_roster_ids and student_id not in demo_roster_ids:
                        continue
                    curr = store.get_or_create_student_state(class_id, student_id)
                    if event.get("event_type") == "quiz_answer" and "is_correct" in event:
                        _apply_quiz_answer_to_student(
                            class_id, student_id, event, build_snapshot=False, allow_remote_embed=False
                        )
                    else:
                        curr["last_ts"] = _safe_nonnegative_int(event.get("event_ts_ms"))
                    store.record_learning_event(class_id, student_id, event)
        except OSError:
            # Keep the API available if a local fixture or event log cannot be read.
            continue
    roster = get_demo_roster("class_scic_01")
    if roster:
        store._class_metadata["class_scic_01"] = {"n_enrolled": len(roster)}


def get_demo_roster(class_id: str) -> list[Dict[str, Any]]:
    """Read the optional, clearly synthetic roster bundled for the LMS demo."""
    roster_path = repo_root / "data" / "demo_class" / class_id / "roster.json"
    if not roster_path.exists():
        return []
    try:
        payload = json.loads(roster_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return payload if isinstance(payload, list) else []


restore_learning_state()

class EventBatchRequest(BaseModel):
    events: List[Dict[str, Any]]
    schema_version: str = "v1.0"

class RecommendationRequest(BaseModel):
    class_id: str
    topic: str = "general"
    time_remaining_minutes: float = 45.0
    current_workload: float = 3.0
    run_simulation: bool = True
    policy_mode: str = "cql_explicit"
    telemetry: Optional[Dict[str, Any]] = Field(default=None, description="Optional client telemetry features; missing fields are automatically imputed via calibrated empirical priors")

class TeacherDecisionRequest(BaseModel):
    decision_id: str
    status: str = Field(..., description="'ACCEPTED', 'MODIFIED', or 'REJECTED'")
    executed_action: Optional[str] = None
    actual_duration_s: Optional[int] = None
    override_reason: Optional[str] = None

class SimulationRequest(BaseModel):
    class_id: str
    candidate_actions: List[str]
    duration_minutes: float = 5.0
    num_samples: int = 10

class QuestionCreateRequest(BaseModel):
    topic: str = "Đại số"
    prompt: str = Field(..., min_length=5, max_length=1000)
    options: List[str] = Field(..., min_length=2, max_length=6)
    correct_index: int = Field(..., ge=0)
    explanation: str = Field(default="", max_length=1000)
    hints: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    image_url: Optional[str] = None

class AssignmentPublishRequest(BaseModel):
    class_id: str = "class_scic_01"
    title: str = Field(..., min_length=2, max_length=120)
    question_ids: List[str] = Field(..., min_length=1, max_length=100)

class StudentAnswerRequest(BaseModel):
    class_id: str = "class_scic_01"
    assignment_id: str
    student_id: str = Field(..., min_length=1, max_length=100)
    question_id: str
    selected_index: int = Field(..., ge=0)
    response_ms: int = Field(default=0, ge=0)
    first_click_ms: Optional[int] = Field(default=None, ge=0)
    hints_used: int = Field(default=0, ge=0)
    attempts: int = Field(default=1, ge=1)
    vle_clicks: Optional[int] = Field(default=None, ge=0)
    completed_questions: Optional[int] = Field(default=None, ge=0)
    total_questions: Optional[int] = Field(default=None, ge=0)
    video_progress: Optional[float] = Field(default=None, ge=0.0)
    focus_ratio: Optional[float] = Field(default=None, ge=0.0)
    cursor_jitter: Optional[float] = Field(default=None, ge=0.0)
    dwell_ms: Optional[int] = Field(default=None, ge=0)
    session_fatigue_estimate: Optional[float] = Field(default=None, ge=0.0)
    prob_frustrated: Optional[float] = Field(default=None, ge=0.0)
    prob_confused: Optional[float] = Field(default=None, ge=0.0)
    prob_concentrating: Optional[float] = Field(default=None, ge=0.0)
    prob_bored: Optional[float] = Field(default=None, ge=0.0)
    step_error_rate: Optional[float] = Field(default=None, ge=0.0)
    step_feedback: Optional[str] = Field(default=None, max_length=120)

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "classtwin_api", "version": "1.0.0"}


def _background_warm_course_embeddings() -> None:
    if not semantic_embedder.embed_url:
        return
    try:
        questions = course_store.list_questions()
        missing = [q for q in questions if not q.get("has_embedding")]
        if not missing:
            # Light ping so Modal container warms asynchronously without blocking Render port binding
            semantic_embedder.embed_one("Phương trình bậc nhất", prefix="passage: ", allow_remote=True)
            return
        for start in range(0, len(missing), 64):
            batch = missing[start : start + 64]
            texts = [
                build_question_semantic_text(
                    topic=str(q.get("topic") or ""),
                    prompt=str(q.get("prompt") or ""),
                    options=q.get("options"),
                    skills=q.get("skills"),
                )
                for q in batch
            ]
            vecs, provider = semantic_embedder.embed_texts(texts, prefix="passage: ", allow_remote=True)
            if provider == "hash_fallback":
                break
            for q, vec in zip(batch, vecs):
                course_store.update_question_embedding(str(q["id"]), vec.tolist())
    except Exception:
        return


@app.on_event("startup")
def _schedule_embedder_warmup():
    if semantic_embedder.embed_url:
        threading.Thread(target=_background_warm_course_embeddings, daemon=True).start()

@app.post("/v1/events:batch")
def ingest_events_batch(req: EventBatchRequest):
    accepted_ids = []
    inference_updates = []
    results_dir = repo_root / "data" / "demo_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    event_log = results_dir / "learning_events.jsonl"
    demo_roster_ids = {row.get("id") for row in get_demo_roster("class_scic_01") if row.get("id")}
    for ev in req.events:
        student_id = ev.get("student_id")
        class_id = ev.get("class_id", "default_class")
        if class_id == "class_scic_01" and demo_roster_ids and student_id not in demo_roster_ids:
            continue
        if student_id:
            event = {
                **ev,
                "event_id": ev.get("event_id") or f"evt_{uuid4().hex[:12]}",
                "event_ts_ms": ev.get("event_ts_ms") or int(time.time() * 1000),
                "received_at": datetime.now(timezone.utc).isoformat(),
            }
            curr = store.get_or_create_student_state(class_id, student_id)
            if event.get("event_type") == "quiz_answer" and "is_correct" in event:
                update_info = _apply_quiz_answer_to_student(class_id, student_id, event, build_snapshot=True)
                _sync_event_to_demo_env(class_id, student_id, event, update_info)
                inference_updates.append({
                    "student_id": student_id,
                    **update_info,
                })
            else:
                curr["last_ts"] = _safe_nonnegative_int(event["event_ts_ms"])
                if event.get("event_type") in ("step_feedback", "video_interact"):
                    event["state_snapshot"] = _build_event_state_snapshot(
                        class_id, event, float(curr.get("mastery_estimate", 0.5))
                    )
                if class_id in demo_envs:
                    _sync_event_to_demo_env(
                        class_id,
                        student_id,
                        event,
                        {
                            "new_mastery": float(curr.get("mastery_estimate", 0.5)),
                            "uncertainty": float(curr.get("uncertainty", 1.0)),
                        },
                    )
            store.record_learning_event(class_id, student_id, event)
            with _event_log_lock:
                with event_log.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(event, ensure_ascii=False) + "\n")
            accepted_ids.append(event["event_id"])
    return {
        "status": "success",
        "accepted_count": len(accepted_ids),
        "accepted_ids": accepted_ids,
        "dkt_active": dkt_inst is not None or semantic_dkt_inst is not None,
        "semantic_dkt_loaded": semantic_dkt_inst is not None,
        "embed_provider": semantic_embedder.last_provider,
        "updates": inference_updates,
    }

@app.get("/v1/classes/{class_id}/state")
def get_class_state(class_id: str):
    summary = store.get_class_summary(class_id)
    env = demo_envs.get(class_id)
    if env is not None and env.students:
        summary["meanAttention"] = round(float(np.mean([s.attention for s in env.students])), 3)
        summary["meanFatigue"] = round(float(np.mean([s.fatigue for s in env.students])), 3)
        summary["workload"] = round(float(env.cumulative_workload), 1)
    return summary

@app.get("/v1/classes/{class_id}/students")
def get_class_students(class_id: str):
    roster = get_demo_roster(class_id)
    profiles = {student.get("id"): student for student in roster}
    stored = {student["id"]: student for student in store.get_students(class_id)}
    env = demo_envs.get(class_id)
    env_by_id = {s.student_id: s for s in env.students} if env is not None else {}
    students = []
    # The bundled roster is authoritative; old simulator IDs must not inflate it.
    selected_ids = [row.get("id") for row in roster if row.get("id")] if roster else list(stored)
    for student_id in selected_ids:
        student = stored.get(student_id)
        if student is None:
            state = store.get_or_create_student_state(class_id, student_id)
            student = {
                "id": student_id,
                "mastery": state["mastery_estimate"],
                "n_obs": state["n_obs"],
                "last_ts": state["last_ts"],
                "recent_events": list(state.get("recent_events", [])),
                "telemetry": dict(state.get("telemetry", {})),
                "state_snapshot": state.get("state_snapshot"),
            }
        env_student = env_by_id.get(student_id)
        telemetry = student.get("telemetry") or {}
        attention = (
            round(float(env_student.attention), 3)
            if env_student is not None
            else round(float(telemetry.get("focus_ratio", 0.80)), 3)
        )
        fatigue = (
            round(float(env_student.fatigue), 3)
            if env_student is not None
            else round(float(telemetry.get("session_fatigue_estimate", 0.15)), 3)
        )
        in_use = any(ev.get("source") == "classtwin_lms" for ev in (student.get("recent_events") or []))
        affect = (
            {k: round(float(v), 3) for k, v in (getattr(env_student, "affect_probs", None) or {}).items()}
            if env_student is not None
            else {
                "concentrating": round(float(telemetry.get("prob_concentrating", 0.58)), 3),
                "confused": round(float(telemetry.get("prob_confused", 0.14)), 3),
                "frustrated": round(float(telemetry.get("prob_frustrated", 0.12)), 3),
                "bored": round(float(telemetry.get("prob_bored", 0.16)), 3),
            }
        )
        profile = profiles.get(student_id, {})
        students.append({
            **student,
            "display_name": profile.get("display_name", student_id),
            "attention": attention,
            "fatigue": fatigue,
            "affect": affect,
            "in_use": in_use,
            "semantic_active": bool(student.get("semantic_active", False) or telemetry.get("semantic_active", False)),
            "embed_provider": telemetry.get("embed_provider"),
        })
    return {"class_id": class_id, "students": students}


class ClaimSlotRequest(BaseModel):
    preferred_id: Optional[str] = None


@app.post("/v1/classes/{class_id}/claim-slot")
def claim_student_slot(class_id: str, req: Optional[ClaimSlotRequest] = None):
    """Atomically allocates an unoccupied learner slot so concurrent LAN testers never collide."""
    with _slot_claim_lock:
        now = time.monotonic()
        claims = _claimed_slots.setdefault(class_id, {})
        for sid, ts in list(claims.items()):
            if now - ts > 900.0:
                del claims[sid]

        roster = get_demo_roster(class_id)
        stored = {s["id"]: s for s in store.get_students(class_id)}
        if not roster and not stored:
            demo_init_classroom(DemoInitRequest(class_id=class_id))
            roster = get_demo_roster(class_id)
            stored = {s["id"]: s for s in store.get_students(class_id)}

        candidate_ids = [row.get("id") for row in roster if row.get("id")] if roster else list(stored)
        display_map = {row.get("id"): row.get("display_name", row.get("id")) for row in roster}

        preferred = req.preferred_id if req else None
        if preferred and preferred in candidate_ids:
            claims[preferred] = now
            return {"student_id": preferred, "display_name": display_map.get(preferred, preferred)}

        for sid in candidate_ids:
            st = stored.get(sid) or {}
            in_use = any(ev.get("source") == "classtwin_lms" for ev in (st.get("recent_events") or []))
            if not in_use and sid not in claims:
                claims[sid] = now
                return {"student_id": sid, "display_name": display_map.get(sid, sid)}

        for sid in candidate_ids:
            if sid not in claims:
                claims[sid] = now
                return {"student_id": sid, "display_name": display_map.get(sid, sid)}

        fallback_id = candidate_ids[0] if candidate_ids else "demo_learner_001"
        return {"student_id": fallback_id, "display_name": display_map.get(fallback_id, fallback_id)}

@app.get("/v1/teacher/questions")
def list_teacher_questions():
    return {"questions": course_store.list_questions()}

@app.post("/v1/teacher/questions", status_code=status.HTTP_201_CREATED)
def create_teacher_question(req: QuestionCreateRequest):
    if req.correct_index >= len(req.options):
        raise HTTPException(status_code=422, detail="correct_index phải trỏ đến một lựa chọn hiện có.")
    if any(not option.strip() for option in req.options):
        raise HTTPException(status_code=422, detail="Các lựa chọn không được để trống.")
    created = course_store.create_question(req.model_dump())
    _ensure_question_embedding(created)
    refreshed = course_store.get_question(created["id"]) or created
    refreshed["embed_provider"] = semantic_embedder.last_provider
    return refreshed

@app.post("/v1/teacher/assignments", status_code=status.HTTP_201_CREATED)
def publish_teacher_assignment(req: AssignmentPublishRequest):
    try:
        return course_store.publish_assignment(req.class_id, req.title, req.question_ids)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

@app.get("/v1/classes/{class_id}/assignments/active")
def get_active_assignment(class_id: str):
    assignment = course_store.get_active_assignment(class_id, include_answers=False)
    if assignment is None:
        raise HTTPException(status_code=404, detail="Lớp hiện chưa được giao bài.")
    return assignment

@app.post("/v1/assignments/{assignment_id}/answers")
def submit_student_answer(assignment_id: str, req: StudentAnswerRequest):
    if req.assignment_id != assignment_id:
        raise HTTPException(status_code=400, detail="assignment_id trong URL và nội dung không khớp.")
    question = course_store.get_assignment_answer(req.class_id, assignment_id, req.question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy câu hỏi trong bài đang được giao.")
    if req.selected_index >= len(question["options"]):
        raise HTTPException(status_code=422, detail="Lựa chọn không hợp lệ.")
    if req.class_id == "class_scic_01":
        roster = {row.get("id") for row in get_demo_roster(req.class_id) if row.get("id")}
        if roster and req.student_id not in roster:
            raise HTTPException(status_code=422, detail="Học viên không có trong danh sách lớp.")
    is_correct = req.selected_index == question["correct_index"]
    event = {
        "event_id": f"answer_{uuid4().hex[:12]}",
        "event_type": "quiz_answer",
        "class_id": req.class_id,
        "assignment_id": assignment_id,
        "student_id": req.student_id,
        "question_id": req.question_id,
        "selected_index": req.selected_index,
        "is_correct": is_correct,
        "response_ms": req.response_ms,
        "hints_used": req.hints_used,
        "attempts": req.attempts,
        "event_ts_ms": int(time.time() * 1000),
        "source": "classtwin_lms",
    }
    optional_fields = (
        "first_click_ms",
        "vle_clicks",
        "completed_questions",
        "total_questions",
        "video_progress",
        "focus_ratio",
        "cursor_jitter",
        "dwell_ms",
        "session_fatigue_estimate",
        "prob_frustrated",
        "prob_confused",
        "prob_concentrating",
        "prob_bored",
        "step_error_rate",
        "step_feedback",
    )
    for field_name in optional_fields:
        val = getattr(req, field_name)
        if val is not None:
            event[field_name] = val

    event_id = event["event_id"]
    grade_log = f"[LMS] Chấm đáp án {req.question_id}: {'Đúng' if is_correct else 'Sai'} (first_click={req.first_click_ms or req.response_ms}ms, hints={req.hints_used}, attempts={req.attempts})."
    with _answer_jobs_lock:
        if len(_answer_jobs) >= _ANSWER_RESULT_LIMIT:
            for old_id, job in list(_answer_jobs.items()):
                if job.done():
                    del _answer_jobs[old_id]
                    if len(_answer_jobs) < _ANSWER_RESULT_LIMIT:
                        break
        _answer_jobs[event_id] = _answer_executor.submit(_process_graded_answer, event, grade_log)

    return {
        "status": "accepted",
        "event_id": event_id,
        "is_correct": is_correct,
        "explanation": question["explanation"],
        "inference_status": "pending",
        "inference_log": [grade_log],
    }


def _process_graded_answer(event: dict[str, Any], grade_log: str) -> dict[str, Any]:
    try:
        batch = ingest_events_batch(EventBatchRequest(events=[event]))
        update = batch["updates"][0]
        state = store.get_student_state(event["class_id"], event["student_id"])
        recorded_event = next(
            (item for item in state["recent_events"] if item.get("event_id") == event["event_id"]),
            {},
        )
        if update["semantic_active"]:
            model_label = f"Semantic-GRU-DKT · {update['embed_provider']}"
        elif update["dkt_active"]:
            model_label = "GRU-DKT"
        else:
            model_label = "Heuristic"
        return {
            "inference_status": "completed",
            "mastery": update["new_mastery"],
            "probe_mastery": update["probe_mastery"],
            "uncertainty": update["uncertainty"],
            "dkt_active": update["dkt_active"],
            "semantic_active": update["semantic_active"],
            "embed_provider": update["embed_provider"],
            "inference_log": [
                grade_log,
                f"[{model_label}] Mastery {update['prev_mastery']:.3f} → {update['new_mastery']:.3f}.",
                "[Digital Engine] Đã cập nhật trạng thái lớp và vector 32 chiều.",
            ],
            "state_snapshot": recorded_event.get("state_snapshot"),
        }
    except Exception:
        logger.exception("Background inference failed for answer %s", event["event_id"])
        return {"inference_status": "failed"}


@app.get("/v1/answers/{event_id}/inference")
def get_answer_inference(event_id: str):
    with _answer_jobs_lock:
        job = _answer_jobs.get(event_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả phân tích của bài nộp.")
    if not job.done():
        return {"inference_status": "pending"}
    return job.result()

@app.get("/v1/policies/status")
def get_policies_status():
    return {
        "active_twin_track": {
            "primary_dkt_track": _model_bundle["primary_dkt_track"],
            "rl_track": _active_rl_track,
            "rl_is_fallback": _rl_is_fallback,
            "semantic_rl_ready": _model_bundle["semantic_rl_ready"],
            "standard_rl_ready": _model_bundle["standard_rl_ready"],
        },
        "dkt_estimator": {
            "loaded": dkt_inst is not None,
            "path": str(dkt_model_path),
            "num_questions": dkt_inst.num_questions if dkt_inst is not None else None,
            "d_hidden": dkt_inst.d_hidden if dkt_inst is not None else None,
            "description": "GRU-DKT Neural Knowledge Tracing (Track: gru_standard)"
        },
        "semantic_dkt_estimator": {
            "loaded": semantic_dkt_inst is not None,
            "path": str(semantic_dkt_model_path),
            "d_emb": semantic_dkt_inst.d_emb if semantic_dkt_inst is not None else None,
            "d_hidden": semantic_dkt_inst.d_hidden if semantic_dkt_inst is not None else None,
            "embedder": semantic_embedder.status(),
            "description": "Semantic-GRU-DKT (Track: semantic_gru · Primary)"
        },
        "cql_explicit": {
            "loaded": cql_inst is not None,
            "track": _active_rl_track,
            "is_fallback": _rl_is_fallback,
            "path": str(cql_model_path),
            "description": "Offline CQL (Hàm thưởng đa mục tiêu cải tiến: Phạt CO2, Phạt dậm chân kiệt sức, Thưởng nghỉ ngơi)"
        },
        "cql_irl": {
            "loaded": irl_inst is not None,
            "track": _active_rl_track,
            "is_fallback": _rl_is_fallback,
            "path": str(irl_model_path),
            "description": "Inverse Reinforcement Learning (Học hàm thưởng ẩn MaxEnt R_psi từ quỹ đạo chuyên gia sư phạm)"
        }
    }

@app.post("/v1/recommendations")
def get_recommendation(req: RecommendationRequest):
    env_instance = demo_envs.get(req.class_id)
    if not env_instance:
        demo_init_classroom(DemoInitRequest(class_id=req.class_id))
        env_instance = demo_envs.get(req.class_id)

    rec = engine.generate_recommendation(
        class_id=req.class_id,
        topic=req.topic,
        time_remaining_minutes=req.time_remaining_minutes,
        current_workload=req.current_workload,
        run_simulation_rollout=req.run_simulation,
        env=env_instance,
        policy_mode=req.policy_mode,
        custom_telemetry=req.telemetry
    )
    embed_info = semantic_embedder.status()
    semantic_students = [s for s in store.get_students(req.class_id) if s.get("semantic_active")]
    model_info = rec.setdefault("model_info", {})
    model_info["semantic_dkt_loaded"] = semantic_dkt_inst is not None
    model_info["semantic_dkt_active"] = bool(semantic_dkt_inst is not None and len(semantic_students) > 0)
    model_info["semantic_students_count"] = len(semantic_students)
    model_info["embed_mode"] = embed_info.get("mode")
    model_info["embed_provider"] = embed_info.get("last_provider")
    model_info["rl_track"] = _active_rl_track
    model_info["rl_is_fallback"] = _rl_is_fallback

    steps = rec.setdefault("inference_steps", [])
    if semantic_dkt_inst is not None:
        provider_label = embed_info.get("last_provider") or embed_info.get("mode")
        if semantic_students:
            sem_line = (
                f"[Semantic-GRU-DKT] ĐÃ CHẠY qua Semantic-GRU 384D cho {len(semantic_students)} học viên LMS "
                f"(Embedder: {provider_label})."
            )
        else:
            sem_line = (
                f"[Semantic-GRU-DKT] Sẵn sàng (384D · 2 lớp · Embedder={embed_info.get('mode')}/{provider_label}); "
                "chưa có bài nộp Toán từ /learn nên lớp đang dùng GRU-DKT 128D."
            )
    else:
        sem_line = "[Semantic-GRU-DKT] Chưa nạp checkpoint semantic_gru_dkt.pt."
    steps.insert(min(2, len(steps)), sem_line)
    if _active_rl_track == "semantic_gru":
        rl_track_note = " (Semantic GRU + RL)"
    elif _rl_is_fallback:
        rl_track_note = " (fallback từ gru_standard do semantic_gru chưa có RL)"
    elif _active_rl_track == "gru_standard":
        rl_track_note = " (GRU Standard + RL)"
    else:
        rl_track_note = " (chưa nạp RL checkpoint -> fallback Heuristic Rule Based)"
    steps.insert(
        min(3, len(steps)),
        f"[RL-Track] Policy đang dùng bộ trọng số: {_active_rl_track}{rl_track_note}.",
    )
    return rec

@app.post("/v1/teacher-decisions")
def record_teacher_decision(req: TeacherDecisionRequest):
    dec = store.get_decision(req.decision_id)
    if not dec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Decision ID {req.decision_id} not found."
        )
    executed_action = req.executed_action or dec.get("recommended_action")
    actual_duration_s = req.actual_duration_s or dec.get("planned_duration_s") or 300
    dec["teacher_status"] = req.status
    dec["executed_action"] = executed_action
    dec["actual_duration_s"] = actual_duration_s
    dec["override_reason"] = req.override_reason
    store.record_decision(req.decision_id, dec)

    class_id = dec.get("class_id", "class_scic_01")
    meta = store._class_metadata.setdefault(class_id, {"n_enrolled": 48, "last_action": "lecture", "cumulative_workload": 0.0})
    workload_cost_map = {"lecture": 1.0, "quiz": 1.4, "groupwork": 1.7, "discussion": 1.3, "break": -0.4}
    dt_factor = max(0.2, float(actual_duration_s) / 300.0)
    if req.status != "REJECTED" and executed_action:
        act_cost = workload_cost_map.get(executed_action, 1.0) * dt_factor
        meta["last_action"] = executed_action
        meta["cumulative_workload"] = round(max(0.0, float(meta.get("cumulative_workload", 0.0)) * 0.95 + act_cost), 2)

    return {
        "status": "recorded",
        "decision_id": req.decision_id,
        "recorded_action": dec["executed_action"],
        "cumulative_workload": meta.get("cumulative_workload", 0.0),
    }

@app.post("/v1/simulations")
def simulate_counterfactuals(req: SimulationRequest):
    # Lấy chính môi trường lớp học đang chạy nếu có để phản ánh đúng thực tế
    env = demo_envs.get(req.class_id)
    if env is None:
        summary = store.get_class_summary(req.class_id)
        env = ClassroomDigitalTwinEnv(
            cohort_size=summary.get("n_enrolled", 48),
            use_real_data=True,
            seed=42,
            dkt_model=dkt_inst,
            semantic_dkt_model=semantic_dkt_inst,
        )
        env.reset()

    results = []
    for act in req.candidate_actions:
        stats = counterfactual_twin_rollout(
            base_env=env,
            candidate_action=act,
            duration_minutes=req.duration_minutes,
            num_mc_samples=req.num_samples
        )
        results.append(stats)

    return {
        "class_id": req.class_id,
        "simulations": results
    }

class DemoInitRequest(BaseModel):
    class_id: str = "class_scic_01"
    cohort_size: int = 48
    seed: Optional[int] = 42
    duration_minutes: float = 180.0
    force_reset: bool = False

class DemoStepRequest(BaseModel):
    class_id: str = "class_scic_01"
    action: str = "lecture"
    duration_minutes: float = 5.0
    auto_step: bool = False

def _build_student_card_payload(
    idx: int,
    learner: Any,
    display_names: Dict[str, Any],
    stored_student: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    student_id = learner.student_id or f"u10{idx:03d}"
    events = (stored_student or {}).get("recent_events") or []
    last_event = events[-1] if events else None
    activity_status = None
    if last_event:
        ev_type = last_event.get("event_type")
        if ev_type == "question_open":
            activity_status = f"Đang làm {last_event.get('question_id', '')}"
        elif ev_type == "step_feedback":
            step_idx = _safe_nonnegative_int(last_event.get("step_index")) + 1
            step_label = "Đã hiểu bước" if last_event.get("step_understood") else "Còn vướng bước"
            activity_status = f"{step_label} {step_idx} ({last_event.get('question_id', '')})"
        elif ev_type == "video_interact":
            activity_status = f"Đang xem video vi mô ({last_event.get('question_id', '')})"
        elif ev_type == "quiz_answer":
            activity_status = f"Đã trả lời {last_event.get('question_id', '')}"
    if events:
        quiz_answers = [ev for ev in events if ev.get("event_type") == "quiz_answer"]
        display_events = quiz_answers if quiz_answers else events[-8:]
        recent_logs = [
            {
                "q": ev.get("question_id") or ev.get("event_type"),
                "ans": (
                    "Đang làm"
                    if ev.get("event_type") == "question_open"
                    else (
                        ("Đã hiểu bước" if ev.get("step_understood") else "Còn vướng bước")
                        if ev.get("event_type") == "step_feedback"
                        else (
                            f"Xem video ({round((ev.get('video_progress') or 0) * 100)}%)"
                            if ev.get("event_type") == "video_interact"
                            else ("Correct" if ev.get("is_correct") else "Incorrect")
                        )
                    )
                ),
                "elapsed": f"{round(ev['response_ms'] / 1000)}s" if ev.get("response_ms") else "—",
                "firstClick": f"{ev['first_click_ms'] / 1000:.1f}s" if ev.get("first_click_ms") is not None else None,
            }
            for ev in display_events
        ]
    else:
        recent_logs = [
            {"q": f"q{1000 + idx}", "ans": "Correct (b)" if learner.mastery > 0.4 else "Incorrect (a)", "elapsed": "22s"},
            {"q": f"q{2000 + idx}", "ans": "Correct (c)" if learner.mastery > 0.55 else "Incorrect (d)", "elapsed": "34s"},
        ]

    mastery_val = (stored_student or {}).get("mastery")
    if mastery_val is None:
        mastery_val = learner.mastery
    return {
        "id": student_id,
        "display_name": display_names.get(student_id, student_id),
        "row": (idx // 8) + 1,
        "col": (idx % 8) + 1,
        "mastery": round(float(mastery_val), 3),
        "attention": round(float(learner.attention), 3),
        "fatigue": round(float(learner.fatigue), 3),
        "isWeak": float(mastery_val) < 0.40,
        "activityStatus": activity_status,
        "recentLogs": recent_logs,
        "telemetry": dict((stored_student or {}).get("telemetry") or {}),
        "affect": {k: round(float(v), 3) for k, v in (getattr(learner, "affect_probs", None) or {}).items()},
        "state_snapshot": (stored_student or {}).get("state_snapshot"),
        "dkt_active": bool((stored_student or {}).get("dkt_active", dkt_inst is not None)),
        "semantic_active": bool((stored_student or {}).get("semantic_active", False)),
        "embed_provider": ((stored_student or {}).get("telemetry") or {}).get("embed_provider"),
    }


def _build_env_telemetry(class_id: str, env: ClassroomDigitalTwinEnv, current_action: str = "lecture") -> Dict[str, Any]:
    summary = store.get_class_summary(class_id, default_enrolled=len(env.students))
    time_rem = max(0.0, round(float(env.episode_duration_minutes - env.time_elapsed_minutes), 1))
    is_completed = bool(time_rem <= 0.0)
    return {
        "meanMastery": round(float(summary["mean_mastery"]), 3),
        "q25Mastery": round(float(summary["q25_mastery"]), 3),
        "q75Mastery": round(float(summary["q75_mastery"]), 3),
        "meanAttention": round(float(np.mean([s.attention for s in env.students])), 3),
        "meanFatigue": round(float(np.mean([s.fatigue for s in env.students])), 3),
        "edaStress": round(float(np.mean([s.eda_stress for s in env.students])), 3),
        "hrStrain": round(float(np.mean([s.hr_strain for s in env.students])), 3),
        "accRestlessness": round(float(np.mean([s.acc_restlessness for s in env.students])), 3),
        "peerClustering": round(float(env.peer_metrics.get("clustering_coef", 0.38)), 3),
        "vleActivity": round(float(env.oulad_priors.get("vle_click_intensity", 0.45)), 3),
        "stepErrorRate": round(float(np.mean([s.step_error_rate for s in env.students])), 3),
        "timeRemainingMinutes": time_rem,
        "timeElapsedMinutes": round(float(env.time_elapsed_minutes), 1),
        "workload": round(float(env.cumulative_workload), 1),
        "co2": round(float(env.context_env["co2_ppm"]), 0),
        "temp": round(float(env.context_env["temp_c"]), 1),
        "noise": round(float(env.context_env["noise_db"]), 1),
        "currentAction": current_action,
        "isCompleted": is_completed,
    }


@app.post("/v1/demo/init-classroom")
def demo_init_classroom(req: DemoInitRequest):
    with _state_sync_lock:
        demo_roster = get_demo_roster(req.class_id)
        display_names = {row.get("id"): row.get("display_name") for row in demo_roster}
        existing_env = demo_envs.get(req.class_id)
        if existing_env is not None and not req.force_reset:
            observed_by_id = {student["id"]: student for student in store.get_students(req.class_id)}
            students_payload = [
                _build_student_card_payload(idx, s, display_names, observed_by_id.get(s.student_id or f"u10{idx:03d}"))
                for idx, s in enumerate(existing_env.students)
            ]
            last_act = (store._class_metadata.get(req.class_id) or {}).get("last_action", "lecture")
            return {
                "status": "attached",
                "class_id": req.class_id,
                "students": students_payload,
                "telemetry": _build_env_telemetry(req.class_id, existing_env, last_act),
            }

        # Khởi tạo Digital Twin thực tế từ ASSISTments, In-Gauge, SocioPatterns và GRU-DKT Neural Estimator
        env = ClassroomDigitalTwinEnv(
            cohort_size=req.cohort_size,
            episode_duration_minutes=req.duration_minutes,
            use_real_data=True,
            seed=req.seed,
            dkt_model=dkt_inst,
            semantic_dkt_model=semantic_dkt_inst,
        )
        env.reset()
        observed_students = store.get_students(req.class_id)
        observed_by_id = {student["id"]: student for student in observed_students}
        if demo_roster:
            env.students = env.students[: len(demo_roster)]
            env.cohort_size = len(env.students)
            for learner, profile in zip(env.students, demo_roster):
                learner.student_id = profile["id"]
                observed = observed_by_id.get(profile["id"])
                if observed is not None:
                    learner.mastery = observed["mastery"]
                    raw_state = store.get_or_create_student_state(req.class_id, profile["id"])
                    hidden_arr = np.asarray(raw_state["hidden"], dtype=np.float32)
                    if np.any(hidden_arr != 0.0):
                        if dkt_inst is not None:
                            learner.hidden_state = _reshape_dkt_hidden(hidden_arr, dkt_inst)
                        elif hidden_arr.size == 128:
                            learner.hidden_state = torch.from_numpy(hidden_arr.reshape(1, 1, 128))
        elif observed_students:
            env.students = env.students[: len(observed_students)]
            env.cohort_size = len(env.students)
            for learner, observed in zip(env.students, observed_students):
                learner.student_id = observed["id"]
                learner.mastery = observed["mastery"]
        if env.peer_matrix is not None:
            env.peer_matrix = env.peer_matrix[: len(env.students), : len(env.students)]
        demo_envs[req.class_id] = env

        store._class_metadata[req.class_id] = {
            "n_enrolled": len(env.students),
            "last_action": "lecture",
            "cumulative_workload": 0.0
        }

        students_payload = []
        for idx, s in enumerate(env.students):
            student_id = s.student_id or f"u10{idx:03d}"
            observed_entry = observed_by_id.get(student_id)
            has_lms_obs = any(ev.get("source") == "classtwin_lms" for ev in ((observed_entry or {}).get("recent_events") or []))
            if not has_lms_obs:
                hidden_vec = s.hidden_state[:, 0, :].cpu().numpy() if s.hidden_state is not None else np.zeros(128, dtype=np.float32)
                store.update_student_state(
                    class_id=req.class_id,
                    student_id=student_id,
                    hidden=hidden_vec,
                    ts_ms=0,
                    mastery=float(s.mastery),
                    dkt_active=(dkt_inst is not None or semantic_dkt_inst is not None),
                )
            students_payload.append(
                _build_student_card_payload(idx, s, display_names, observed_entry)
            )

        return {
            "status": "initialized",
            "class_id": req.class_id,
            "students": students_payload,
            "telemetry": _build_env_telemetry(req.class_id, env, "lecture"),
        }

@app.post("/v1/demo/step-classroom")
def demo_step_classroom(req: DemoStepRequest):
    with _state_sync_lock:
        env = demo_envs.get(req.class_id)
        if not env:
            demo_init_classroom(DemoInitRequest(class_id=req.class_id))
            env = demo_envs[req.class_id]

        now = time.monotonic()
        if req.auto_step and (now - _last_step_ts.get(req.class_id, 0.0)) < 3.5:
            stored_by_id = {row["id"]: row for row in store.get_students(req.class_id)}
            display_names = {row.get("id"): row.get("display_name") for row in get_demo_roster(req.class_id)}
            students_payload = [
                _build_student_card_payload(idx, s, display_names, stored_by_id.get(s.student_id))
                for idx, s in enumerate(env.students)
            ]
            tel = _build_env_telemetry(req.class_id, env, req.action)
            return {
                "status": "throttled",
                "action_executed": req.action,
                "reward": 0.0,
                "is_completed": tel["isCompleted"],
                "students": students_payload,
                "telemetry": tel,
            }

        stored_before = {row["id"]: row for row in store.get_students(req.class_id)}
        tester_ids = {
            sid for sid, row in stored_before.items()
            if any(ev.get("source") == "classtwin_lms" for ev in (row.get("recent_events") or []))
        }
        tester_snapshots: Dict[str, Dict[str, float]] = {}
        for learner in env.students:
            if learner.student_id in tester_ids:
                tester_snapshots[learner.student_id] = {
                    "attention": float(learner.attention),
                    "fatigue": float(learner.fatigue),
                }

        _, reward, done, info = env.step(action=req.action, duration_minutes=req.duration_minutes)
        _last_step_ts[req.class_id] = time.monotonic()

        stored_by_id = {row["id"]: row for row in store.get_students(req.class_id)}
        students_payload = []
        display_names = {row.get("id"): row.get("display_name") for row in get_demo_roster(req.class_id)}
        for idx, s in enumerate(env.students):
            stored_entry = stored_by_id.get(s.student_id)
            if s.student_id in tester_ids or any(ev.get("source") == "classtwin_lms" for ev in ((stored_entry or {}).get("recent_events") or [])):
                s.mastery = float((stored_entry or {}).get("mastery", s.mastery))
                tel_entry = (stored_entry or {}).get("telemetry") or {}
                if tel_entry.get("focus_ratio") is not None:
                    s.attention = float(tel_entry["focus_ratio"])
                elif s.student_id in tester_snapshots:
                    s.attention = tester_snapshots[s.student_id]["attention"]
                if tel_entry.get("session_fatigue_estimate") is not None:
                    s.fatigue = float(tel_entry["session_fatigue_estimate"])
                elif s.student_id in tester_snapshots:
                    s.fatigue = tester_snapshots[s.student_id]["fatigue"]
            else:
                hidden_vec = s.hidden_state[:, 0, :].cpu().numpy() if s.hidden_state is not None else np.zeros(128, dtype=np.float32)
                store.update_student_state(
                    class_id=req.class_id,
                    student_id=s.student_id,
                    hidden=hidden_vec,
                    ts_ms=int(env.time_elapsed_minutes * 60 * 1000),
                    mastery=float(s.mastery),
                    uncertainty=float(s.uncertainty),
                    dkt_active=(dkt_inst is not None or semantic_dkt_inst is not None),
                )
            students_payload.append(
                _build_student_card_payload(idx, s, display_names, stored_entry)
            )

        tel = _build_env_telemetry(req.class_id, env, req.action)
        return {
            "status": "stepped",
            "action_executed": req.action,
            "reward": float(reward),
            "is_completed": tel["isCompleted"],
            "students": students_payload,
            "telemetry": tel,
        }

# Mount Web Dashboard (Ưu tiên React Frontend Build, fallback static web)
repo_root = Path(__file__).resolve().parent.parent.parent.parent
react_dist = repo_root / "frontend" / "dist"
legacy_web_dir = Path(__file__).resolve().parent.parent / "web"

media_dir = (react_dist / "media") if (react_dist / "media").exists() else (repo_root / "frontend" / "public" / "media")
if media_dir.exists():
    app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")

if react_dist.exists() and (react_dist / "index.html").exists():
    if (react_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(react_dist / "assets")), name="assets")

    @app.get("/")
    def serve_dashboard():
        return FileResponse(str(react_dist / "index.html"))

    if (react_dist / "favicon.svg").exists():
        @app.get("/favicon.svg")
        def serve_favicon():
            return FileResponse(str(react_dist / "favicon.svg"))

    @app.get("/{spa_path:path}")
    def serve_spa_route(spa_path: str):
        if spa_path.startswith("v1/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        return FileResponse(str(react_dist / "index.html"))
elif legacy_web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(legacy_web_dir)), name="static")

    @app.get("/")
    def serve_dashboard():
        return FileResponse(str(legacy_web_dir / "index.html"))


