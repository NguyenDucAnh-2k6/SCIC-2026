import numpy as np
from src.classtwin.twin.classroom_env import ClassroomDigitalTwinEnv
from src.classtwin.twin.scenarios import counterfactual_twin_rollout, MultiSourceScenarioGenerator
from src.classtwin.data.telemetry_state import build_state_vector, STATE_DIM_EXTENDED, STATE_DIM_LEGACY

def test_classroom_env_step():
    # Test extended 32-dimensional multi-source state vector
    env = ClassroomDigitalTwinEnv(cohort_size=30, episode_duration_minutes=30.0, d_state=32, seed=42)
    s0 = env.reset()
    assert s0.shape == (32,)
    assert 0.0 <= s0[0] <= 1.0  # mean mastery
    assert 0.0 <= s0[12] <= 1.0 # EDA stress
    assert 0.0 <= s0[16] <= 1.5 # CO2 norm

    next_s, reward, done, info = env.step("quiz", duration_minutes=3.0)
    assert next_s.shape == (32,)
    assert isinstance(reward, float)
    assert not done
    assert "delta_mean_mastery" in info
    assert "wearable_stress_penalty" in info

def test_legacy_12dim_compatibility():
    # Backward compatibility with 12-dimensional legacy mode
    env_legacy = ClassroomDigitalTwinEnv(cohort_size=25, episode_duration_minutes=30.0, d_state=12, seed=42)
    s_leg = env_legacy.reset()
    assert s_leg.shape == (12,)
    s_next, _, _, _ = env_legacy.step("lecture", duration_minutes=5.0)
    assert s_next.shape == (12,)

def test_missing_telemetry_imputation():
    # Real-world deployment API test: client sends only partial telemetry
    partial_telemetry = {
        "meanMastery": 0.62,
        "timeRemainingMinutes": 45.0,
        "co2": 720.0
    }
    state_vec, mask, feat_dict = build_state_vector(partial_telemetry, d_state=32, return_mask=True)
    assert state_vec.shape == (32,)
    assert mask.shape == (32,)
    assert mask[0] == 1.0   # mean_mastery was observed
    assert mask[12] == 0.0  # eda_stress was imputed with empirical prior
    assert feat_dict["mean_mastery"] == 0.62
    assert feat_dict["eda_stress_level"] > 0.0

def test_counterfactual_rollout():
    env = ClassroomDigitalTwinEnv(cohort_size=20, episode_duration_minutes=30.0, seed=42)
    env.reset()
    stats = counterfactual_twin_rollout(
        base_env=env,
        candidate_action="discussion",
        duration_minutes=5.0,
        num_mc_samples=5
    )
    assert "median_reward" in stats
    assert "p10_reward" in stats
    assert "p90_reward" in stats
    assert stats["p10_reward"] <= stats["p90_reward"]

def test_multi_source_scenario_generator():
    env = ClassroomDigitalTwinEnv(cohort_size=25, episode_duration_minutes=20.0, d_state=32, seed=42)
    gen = MultiSourceScenarioGenerator(base_env=env)
    rollouts = gen.generate_pretraining_rollouts(num_episodes=2, randomize_cohorts=True)
    assert rollouts["states"].shape[1] == 32
    assert rollouts["next_states"].shape[1] == 32
    assert len(rollouts["actions"]) == len(rollouts["rewards"])
    assert rollouts["total_transitions"] > 0

def test_multilayer_dkt_in_classroom_env():
    from src.classtwin.state_estimation.gru_dkt import GRUDKT
    dkt_2layer = GRUDKT(num_questions=50, d_model=32, d_hidden=128, num_layers=2)
    env = ClassroomDigitalTwinEnv(
        cohort_size=10,
        episode_duration_minutes=20.0,
        use_real_data=False,
        dkt_model=dkt_2layer,
        probe_indices=[1, 2, 3, 4],
        seed=42,
    )
    s0 = env.reset()
    assert s0.shape == (32,)
    assert env.students[0].hidden_state.shape == (2, 1, 128)
    s1, _, _, _ = env.step("quiz", duration_minutes=3.0)
    assert s1.shape == (32,)
    assert env.students[0].hidden_state.shape == (2, 1, 128)


def test_semantic_gru_dkt_in_classroom_env_and_clone():
    import torch
    from src.classtwin.state_estimation.semantic_gru_dkt import SemanticGRUDKT

    sem_model = SemanticGRUDKT(d_emb=16, d_model=16, d_hidden=64, num_layers=2)
    probes = np.eye(16, dtype=np.float32)[:4]
    env = ClassroomDigitalTwinEnv(
        cohort_size=8,
        episode_duration_minutes=20.0,
        use_real_data=False,
        semantic_dkt_model=sem_model,
        semantic_probe_embs=probes,
        seed=42,
    )
    s0 = env.reset()
    assert s0.shape == (32,)
    assert env.students[0].semantic_hidden_state.shape == (2, 1, 64)

    cloned = env.clone()
    assert cloned.semantic_dkt_model is sem_model
    assert cloned.students[0].semantic_hidden_state.shape == (2, 1, 64)

    s1, _, _, _ = env.step("quiz", duration_minutes=3.0)
    assert s1.shape == (32,)
    assert not torch.equal(cloned.students[0].semantic_hidden_state, env.students[0].semantic_hidden_state)


def test_resolve_twin_model_bundle_tracks_and_fallback():
    import tempfile
    from pathlib import Path
    from src.classtwin.utils.model_paths import (
        TRACK_SEMANTIC,
        TRACK_STANDARD,
        resolve_twin_model_bundle,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        models_root = Path(tmpdir) / "models"
        sem_dir = models_root / TRACK_SEMANTIC
        std_dir = models_root / TRACK_STANDARD
        sem_dir.mkdir(parents=True, exist_ok=True)
        std_dir.mkdir(parents=True, exist_ok=True)

        (std_dir / "gru_dkt.pt").write_bytes(b"std_dkt")
        (std_dir / "cql_policy.pt").write_bytes(b"std_cql")
        (std_dir / "irl_cql_policy.pt").write_bytes(b"std_irl")
        (sem_dir / "semantic_gru_dkt.pt").write_bytes(b"sem_dkt")

        bundle_fb = resolve_twin_model_bundle(models_root)
        assert bundle_fb["primary_dkt_track"] == TRACK_SEMANTIC
        assert bundle_fb["rl_track"] == TRACK_STANDARD
        assert bundle_fb["rl_is_fallback"] is True
        assert bundle_fb["semantic_rl_ready"] is False
        assert bundle_fb["standard_rl_ready"] is True
        assert bundle_fb["cql_policy"] == std_dir / "cql_policy.pt"

        (sem_dir / "cql_policy.pt").write_bytes(b"sem_cql")
        bundle_sem = resolve_twin_model_bundle(models_root)
        assert bundle_sem["primary_dkt_track"] == TRACK_SEMANTIC
        assert bundle_sem["rl_track"] == TRACK_SEMANTIC
        assert bundle_sem["rl_is_fallback"] is False
        assert bundle_sem["semantic_rl_ready"] is True
        assert bundle_sem["cql_policy"] == sem_dir / "cql_policy.pt"
