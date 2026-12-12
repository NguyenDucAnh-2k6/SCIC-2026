import torch
import numpy as np
from src.classtwin.policies.cql import DiscreteCQL
from src.classtwin.policies.action_space import get_valid_action_mask, PEDAGOGICAL_ACTIONS

def test_action_masking():
    mask = get_valid_action_mask(time_remaining_minutes=2.0, current_cumulative_workload=0.0)
    assert len(mask) == len(PEDAGOGICAL_ACTIONS)
    assert sum(mask) >= 1

def test_cql_train_step_12dim():
    cql = DiscreteCQL(d_state=12, num_actions=5, d_hidden=32)
    s = torch.randn(8, 12)
    a = torch.randint(0, 5, (8,))
    r = torch.randn(8)
    next_s = torch.randn(8, 12)
    dur = torch.full((8,), 300.0)
    d = torch.zeros(8)
    masks = torch.ones(8, 5)

    metrics = cql.train_batch(s, a, r, next_s, dur, d, masks)
    assert "total_loss" in metrics
    assert "bellman_loss" in metrics
    assert "cql_loss" in metrics
    assert not np.isnan(metrics["total_loss"])


def test_train_cql_policy_semantic_gru_track():
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace
    from src.classtwin.policies.trainer import train_cql_policy
    from src.classtwin.state_estimation.semantic_gru_dkt import SemanticGRUDKT, save_semantic_gru_dkt
    from src.classtwin.utils.model_paths import TRACK_SEMANTIC

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        out_dir = tmp_path / "output"
        data_dir = tmp_path / "data"
        sem_ckpt_path = out_dir / "models" / TRACK_SEMANTIC / "semantic_gru_dkt.pt"
        sem_model = SemanticGRUDKT(d_emb=16, d_model=16, d_hidden=32, num_layers=1)
        save_semantic_gru_dkt(sem_model, sem_ckpt_path)

        cfg = SimpleNamespace(
            data=SimpleNamespace(data_root=str(data_dir), datasets={}),
            twin=SimpleNamespace(use_real_data=False, class_id=12262, default_cohort_size=8),
            policy=SimpleNamespace(d_state=32, d_hidden=32, learning_rate=3e-4, cql_alpha=1.0, batch_size=16),
        )
        probes = np.eye(16, dtype=np.float32)[:4]
        ckpt_path, meta = train_cql_policy(
            cfg=cfg,
            output_dir=out_dir,
            episodes=2,
            train_steps=2,
            reward_mode="explicit",
            data_root=data_dir,
            use_cache=False,
            estimator_track=TRACK_SEMANTIC,
            semantic_probe_embs=probes,
        )
        assert ckpt_path.exists()
        assert ckpt_path.parent.name == TRACK_SEMANTIC
        assert meta["estimator_track"] == TRACK_SEMANTIC
        assert (data_dir / "cache" / f"rollout_transitions_explicit_{TRACK_SEMANTIC}_dim32.pt").exists()

def test_cql_train_step_32dim():
    cql = DiscreteCQL(d_state=32, num_actions=5, d_hidden=32)
    s = torch.randn(8, 32)
    a = torch.randint(0, 5, (8,))
    r = torch.randn(8)
    next_s = torch.randn(8, 32)
    dur = torch.full((8,), 300.0)
    d = torch.zeros(8)
    masks = torch.ones(8, 5)

    metrics = cql.train_batch(s, a, r, next_s, dur, d, masks)
    assert "total_loss" in metrics
    assert not np.isnan(metrics["total_loss"])
