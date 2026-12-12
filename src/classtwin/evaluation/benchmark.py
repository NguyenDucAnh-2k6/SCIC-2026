"""
ClassTwin Rigorous Pre-Deployment Benchmark Suite:
Evaluates Neural Estimator (GRU-DKT), Offline RL Policy (Discrete CQL),
Latent IRL Policy, and baseline heuristics over multi-source Digital Twin environment.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
from tqdm import tqdm

from classtwin.state_estimation.gru_dkt import GRUDKT, load_gru_dkt_checkpoint
from classtwin.state_estimation.calibration import compute_ece, compute_brier
from classtwin.state_estimation.probe_mastery import compute_probe_mastery
from classtwin.state_estimation.semantic_embedder import SemanticEmbedder, build_question_semantic_text
from classtwin.state_estimation.semantic_gru_dkt import (
    compute_semantic_probe_mastery,
    load_semantic_gru_dkt_checkpoint,
)
from classtwin.utils.model_paths import TRACK_SEMANTIC, TRACK_STANDARD, resolve_model_file, resolve_twin_model_bundle
from classtwin.policies.cql import DiscreteCQL
from classtwin.policies.action_space import PEDAGOGICAL_ACTIONS, DEFAULT_DURATIONS_MINUTES, get_valid_action_mask
from classtwin.policies.rules import RuleBasedPolicy
from classtwin.twin.classroom_env import ClassroomDigitalTwinEnv
from classtwin.utils.logging import get_logger

logger = get_logger("classtwin.evaluation.benchmark")

def evaluate_gru_dkt(model_path: Path) -> Dict[str, Any]:
    if not model_path.exists():
        logger.warning(f"Model checkpoint not found at {model_path}. Skipping.")
        return {"status": "missing_checkpoint"}

    model = load_gru_dkt_checkpoint(model_path)
    if model is None:
        return {"status": "missing_checkpoint"}

    probes = [101, 102, 103, 104, 105, 106, 107, 108]
    hidden = torch.zeros(model.num_layers, 1, model.d_hidden)
    initial_mastery, initial_unc = compute_probe_mastery(model, hidden, probes, n_observed=0)

    q_seq = torch.tensor([[101, 102, 103, 104, 105, 106, 107, 108, 109, 110]], dtype=torch.long)
    resp_correct = torch.ones((1, 10), dtype=torch.float32)
    el_seq = torch.full((1, 10), 15.0, dtype=torch.float32)

    logits_c, hidden_c = model(q_seq, resp_correct, el_seq)
    mastery_c, unc_c = compute_probe_mastery(model, hidden_c, probes, n_observed=10)

    resp_incorrect = torch.zeros((1, 10), dtype=torch.float32)
    logits_inc, hidden_inc = model(q_seq, resp_incorrect, el_seq)
    mastery_inc, unc_inc = compute_probe_mastery(model, hidden_inc, probes, n_observed=10)

    target_logits_c = logits_c.gather(2, q_seq.unsqueeze(-1)).squeeze(-1)
    probs_c = torch.sigmoid(target_logits_c).squeeze(0).detach().numpy()
    labels_c = resp_correct.squeeze(0).numpy()
    ece_c = compute_ece(probs_c, labels_c)
    brier_c = compute_brier(probs_c, labels_c)

    results = {
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "num_layers": model.num_layers,
        "initial_mastery": round(float(initial_mastery), 4),
        "post_correct_mastery": round(float(mastery_c), 4),
        "post_incorrect_mastery": round(float(mastery_inc), 4),
        "mastery_responsiveness_delta": round(float(mastery_c - mastery_inc), 4),
        "uncertainty_initial": round(float(initial_unc), 4),
        "uncertainty_post_10_obs": round(float(unc_c), 4),
        "sample_ece": round(float(ece_c), 4),
        "sample_brier": round(float(brier_c), 4)
    }
    return results


def evaluate_semantic_gru_dkt(model_path: Path) -> Dict[str, Any]:
    if not model_path.exists():
        logger.warning(f"Semantic checkpoint not found at {model_path}. Skipping.")
        return {"status": "missing_checkpoint"}

    model = load_semantic_gru_dkt_checkpoint(model_path)
    if model is None:
        return {"status": "missing_checkpoint"}

    embedder = SemanticEmbedder(embed_url="", dim=model.d_emb)
    math_texts = [
        build_question_semantic_text("Đại số", "Giải phương trình 2x + 6 = 14", None, ["Linear Equations"]),
        build_question_semantic_text("Đại số", "Tìm x biết 3x - 5 = 10", None, ["Solving Two-Step Equations"]),
        build_question_semantic_text("Đại số", "Rút gọn 3(a + 2) - a", None, ["Distributive Property"]),
    ]
    probe_vecs, _ = embedder.embed_texts(math_texts)
    hidden_c = torch.zeros(model.num_layers, 1, model.d_hidden)
    hidden_inc = torch.zeros(model.num_layers, 1, model.d_hidden)
    init_m, init_u = compute_semantic_probe_mastery(model, hidden_c, probe_vecs, n_observed=0)

    for step_idx in range(6):
        vec = probe_vecs[step_idx % len(probe_vecs)]
        _, hidden_c = model.step_single(vec, 1.0, 10000.0, hidden_c)
        _, hidden_inc = model.step_single(vec, 0.0, 10000.0, hidden_inc)

    m_c, unc_c = compute_semantic_probe_mastery(model, hidden_c, probe_vecs, n_observed=6)
    m_inc, _ = compute_semantic_probe_mastery(model, hidden_inc, probe_vecs, n_observed=6)

    meta_file = model_path.parent.parent / "artifacts" / "semantic_metadata.json"
    trained_meta = {}
    if meta_file.exists():
        try:
            trained_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except OSError:
            trained_meta = {}

    return {
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "d_emb": model.d_emb,
        "d_model": model.d_model,
        "d_hidden": model.d_hidden,
        "num_layers": model.num_layers,
        "initial_mastery": round(float(init_m), 4),
        "post_correct_mastery": round(float(m_c), 4),
        "post_incorrect_mastery": round(float(m_inc), 4),
        "mastery_responsiveness_delta": round(float(m_c - m_inc), 4),
        "uncertainty_initial": round(float(init_u), 4),
        "uncertainty_post_6_obs": round(float(unc_c), 4),
        "trained_val_auc": trained_meta.get("val_auc"),
        "trained_val_ece": trained_meta.get("val_ece"),
        "trained_val_brier": trained_meta.get("val_brier"),
    }

def evaluate_policy_rollouts(
    policy_name: str,
    policy_fn,
    num_episodes: int = 15,
    episode_duration_minutes: float = 90.0,
    dkt_model: Optional[GRUDKT] = None,
    d_state: int = 32,
    data_root: Optional[Path] = None,
    semantic_dkt_model: Optional[Any] = None,
) -> Dict[str, Any]:
    env = ClassroomDigitalTwinEnv(
        cohort_size=48,
        episode_duration_minutes=episode_duration_minutes,
        use_real_data=True,
        d_state=d_state,
        seed=42,
        dkt_model=dkt_model,
        semantic_dkt_model=semantic_dkt_model,
        data_root=data_root
    )

    action_counts = {a: 0 for a in PEDAGOGICAL_ACTIONS}
    cumulative_rewards, delta_masteries, delta_q25s, final_fatigues, max_fatigues = [], [], [], [], []
    fatigue_violations, co2_violations, total_steps = 0, 0, 0

    for ep in tqdm(range(num_episodes), desc=f"Benchmark [{policy_name}]", unit="ep", leave=False):
        state = env.reset()
        done = False
        ep_reward = 0.0
        init_m = np.mean([s.mastery for s in env.students])
        init_q25 = np.percentile([s.mastery for s in env.students], 25)
        ep_max_fat = 0.0

        while not done:
            rem_time = max(0.0, env.episode_duration_minutes - env.time_elapsed_minutes)
            mask = get_valid_action_mask(rem_time, env.cumulative_workload)
            action = policy_fn(state, mask, env)
            action_counts[action] += 1
            dur = DEFAULT_DURATIONS_MINUTES[action]

            mean_fat = float(np.mean([s.fatigue for s in env.students]))
            co2_ppm = float(env.context_env.get("co2_ppm", 600.0))
            if mean_fat > 0.50 and action != "break":
                fatigue_violations += 1
            if co2_ppm > 1000.0 and action != "break":
                co2_violations += 1

            ep_max_fat = max(ep_max_fat, mean_fat)
            state, reward, done, _ = env.step(action, duration_minutes=dur)
            ep_reward += reward
            total_steps += 1

        final_m = np.mean([s.mastery for s in env.students])
        final_q25 = np.percentile([s.mastery for s in env.students], 25)
        cumulative_rewards.append(ep_reward)
        delta_masteries.append(final_m - init_m)
        delta_q25s.append(final_q25 - init_q25)
        final_fatigues.append(float(np.mean([s.fatigue for s in env.students])))
        max_fatigues.append(ep_max_fat)

    total_acts = sum(action_counts.values())
    probs = [c / total_acts for c in action_counts.values() if c > 0]
    entropy = -float(np.sum(probs * np.log2(probs))) if probs else 0.0
    norm_entropy = entropy / np.log2(len(PEDAGOGICAL_ACTIONS))
    dom_action = max(action_counts, key=action_counts.get)
    dom_pct = action_counts[dom_action] / total_acts

    return {
        "policy_name": policy_name,
        "mean_cumulative_reward": round(float(np.mean(cumulative_rewards)), 3),
        "mean_delta_mastery": round(float(np.mean(delta_masteries)), 4),
        "mean_delta_q25_equity": round(float(np.mean(delta_q25s)), 4),
        "mean_final_fatigue": round(float(np.mean(final_fatigues)), 3),
        "mean_max_fatigue": round(float(np.mean(max_fatigues)), 3),
        "fatigue_violation_rate": round(fatigue_violations / max(1, total_steps), 4),
        "co2_violation_rate": round(co2_violations / max(1, total_steps), 4),
        "action_entropy": round(entropy, 3),
        "normalized_entropy": round(norm_entropy, 3),
        "dominant_action": f"{dom_action} ({dom_pct*100:.1f}%)",
        "action_distribution": {k: round(v / total_acts * 100, 1) for k, v in action_counts.items()},
        "mode_collapse": bool(norm_entropy < 0.40 or dom_pct > 0.80)
    }

def run_comprehensive_evaluation(
    output_dir: Path,
    num_episodes: int = 15,
    d_state: int = 32,
    data_root: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Executes benchmark over GRU-DKT, CQL, IRL, and baseline policies.
    """
    logger.info("=== CLASSTWIN COMPREHENSIVE BENCHMARK EVALUATION ===")
    models_dir = output_dir / "models"
    artifacts_dir = output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    bundle = resolve_twin_model_bundle(models_dir)
    dkt_path = bundle["gru_dkt"] or (models_dir / TRACK_STANDARD / "gru_dkt.pt")
    sem_path = bundle["semantic_gru_dkt"] or (models_dir / TRACK_SEMANTIC / "semantic_gru_dkt.pt")

    dkt_results = evaluate_gru_dkt(dkt_path)
    semantic_dkt_results = evaluate_semantic_gru_dkt(sem_path)

    dkt_model = load_gru_dkt_checkpoint(dkt_path) if dkt_path.exists() else None
    sem_model = load_semantic_gru_dkt_checkpoint(sem_path) if sem_path.exists() else None

    def uniform_random_policy(state, mask, env):
        valid = [i for i, m in enumerate(mask) if m == 1]
        return PEDAGOGICAL_ACTIONS[np.random.choice(valid)]

    rule_engine = RuleBasedPolicy()
    def rule_based_policy(state, mask, env):
        act, _ = rule_engine.select_action(
            {"mean_mastery": float(state[0]), "mean_fatigue": float(state[6]), "rho_low": float(state[2]), "mean_attention": float(state[5])},
            mask
        )
        return act

    def load_cql_callable(ckpt_path: Optional[Path]):
        cql = DiscreteCQL(d_state=d_state, num_actions=len(PEDAGOGICAL_ACTIONS))
        if ckpt_path is not None and ckpt_path.exists():
            state_dict = torch.load(ckpt_path, map_location="cpu")
            in_dim = state_dict.get("net.0.weight", torch.empty(0, 0)).shape[1] if "net.0.weight" in state_dict else None
            if in_dim == d_state:
                cql.q_net.load_state_dict(state_dict)
            else:
                logger.warning(
                    f"Checkpoint '{ckpt_path.name}' has dimension {in_dim} != current d_state {d_state}. "
                    "Skipping stale checkpoint."
                )
        last_act = [None]
        def cql_policy(state, mask, env):
            idx, act = cql.select_action(state, mask, deterministic=False, temperature=0.35, repetition_action_idx=last_act[0], repetition_penalty=1.2)
            last_act[0] = idx
            return act
        return cql_policy

    def eval_track(track_name: str, eval_dkt=None, eval_sem=None) -> Dict[str, Any]:
        cql_p = resolve_model_file(models_dir, track_name, "cql_policy.pt", allow_legacy_flat=(track_name == TRACK_STANDARD))
        irl_p = resolve_model_file(models_dir, track_name, "irl_cql_policy.pt", allow_legacy_flat=(track_name == TRACK_STANDARD))
        if cql_p is None and irl_p is None:
            return {"status": "missing_rl_checkpoints"}

        cql_fn = load_cql_callable(cql_p)
        irl_fn = load_cql_callable(irl_p or cql_p)
        track_policies = {
            "Uniform Random": uniform_random_policy,
            "Expert Heuristic": rule_based_policy,
            "CQL (Explicit)": cql_fn,
            "IRL-CQL (Latent)": irl_fn,
        }
        reports = {}
        for name, p_fn in track_policies.items():
            logger.info(f"Benchmarking [{track_name}] policy: {name} ({num_episodes} episodes)...")
            reports[name] = evaluate_policy_rollouts(
                name,
                p_fn,
                num_episodes=num_episodes,
                d_state=d_state,
                dkt_model=eval_dkt,
                semantic_dkt_model=eval_sem,
                data_root=data_root,
            )
        return reports

    active_cql = bundle["cql_policy"]
    active_irl = bundle["irl_cql_policy"] or active_cql
    cql_callable = load_cql_callable(active_cql)
    irl_callable = load_cql_callable(active_irl)

    policies = {
        "Uniform Random": uniform_random_policy,
        "Expert Heuristic": rule_based_policy,
        "CQL (Explicit)": cql_callable,
        "IRL-CQL (Latent)": irl_callable
    }

    active_sem = sem_model if bundle["rl_track"] == TRACK_SEMANTIC else None
    active_dkt = None if active_sem is not None else dkt_model

    policy_reports = {}
    for name, p_fn in policies.items():
        logger.info(f"Benchmarking active policy [{bundle['rl_track']}]: {name} ({num_episodes} episodes)...")
        rep = evaluate_policy_rollouts(
            name,
            p_fn,
            num_episodes=num_episodes,
            d_state=d_state,
            dkt_model=active_dkt,
            semantic_dkt_model=active_sem,
            data_root=data_root,
        )
        policy_reports[name] = rep

    track_reports = {
        "active_rl_track": bundle["rl_track"],
        "rl_is_fallback": bundle["rl_is_fallback"],
        "semantic_gru": eval_track(TRACK_SEMANTIC, eval_dkt=None, eval_sem=sem_model),
        "gru_standard": eval_track(TRACK_STANDARD, eval_dkt=dkt_model, eval_sem=None),
    }

    full_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%SZ"),
        "state_estimator": dkt_results,
        "semantic_state_estimator": semantic_dkt_results,
        "policies": policy_reports,
        "tracks": track_reports,
    }
    report_file = artifacts_dir / "evaluation_report.json"
    def np_json_default(obj):
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return str(obj)

    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, default=np_json_default)

    logger.info(f"Evaluation complete. Report saved to {report_file}")
    return full_report

