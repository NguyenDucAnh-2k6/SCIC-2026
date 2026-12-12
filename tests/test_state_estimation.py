import tempfile
from pathlib import Path
import torch
import numpy as np
from src.classtwin.state_estimation.bkt import BayesianKnowledgeTracing
from src.classtwin.state_estimation.gru_dkt import GRUDKT
from src.classtwin.state_estimation.probe_mastery import compute_probe_mastery
from src.classtwin.state_estimation.calibration import compute_ece, compute_brier
from src.classtwin.state_estimation.semantic_embedder import (
    SemanticEmbedder,
    _parse_hf_router_embeddings,
    build_question_semantic_text,
)
from src.classtwin.state_estimation.semantic_gru_dkt import (
    SemanticGRUDKT,
    compute_semantic_probe_mastery,
    load_semantic_gru_dkt_checkpoint,
    save_semantic_gru_dkt,
)
from src.classtwin.state_estimation.semantic_trainer import train_semantic_dkt

def test_bkt_updates():
    bkt = BayesianKnowledgeTracing(p_l0=0.2, p_t=0.1, p_g=0.25, p_s=0.1)
    # Successive correct answers should increase mastery monotonically
    m1 = bkt.update_posterior(0.2, is_correct=True)
    m2 = bkt.update_posterior(m1, is_correct=True)
    assert m1 > 0.2
    assert m2 > m1

def test_gru_dkt_forward():
    model = GRUDKT(num_questions=10, d_model=32, d_hidden=64)
    q = torch.tensor([[1, 2, 3]], dtype=torch.long)
    resp = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    el = torch.tensor([[9.0, 10.0, 9.5]], dtype=torch.float32)

    logits, hidden = model(q, resp, el)
    assert logits.shape == (1, 3, 11)
    assert hidden.shape == (1, 1, 64)

def test_probe_mastery_computation():
    model = GRUDKT(num_questions=10, d_model=32, d_hidden=64)
    hidden = torch.zeros(1, 1, 64)
    probes = [1, 2, 3, 4]
    mastery, uncertainty = compute_probe_mastery(model, hidden, probes, n_observed=5)
    assert 0.0 <= mastery <= 1.0
    assert uncertainty > 0.0

def test_calibration_metrics():
    probs = np.array([0.9, 0.8, 0.2, 0.1])
    labels = np.array([1, 1, 0, 0])
    ece = compute_ece(probs, labels)
    brier = compute_brier(probs, labels)
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= brier <= 1.0

def test_semantic_embedder_and_gru_dkt():
    embedder = SemanticEmbedder(embed_url="", dim=384)
    t1 = build_question_semantic_text("Đại số", "Giải phương trình 2x + 4 = 10", ["x=2", "x=3"], ["Phương trình bậc nhất"])
    t2 = build_question_semantic_text("Algebra", "Linear Equations", None, ["Linear Equations"])
    vecs, provider = embedder.embed_texts([t1, t2])
    assert provider == "hash_fallback"
    assert vecs.shape == (2, 384)
    assert float(np.dot(vecs[0], vecs[1])) > 0.0
    parsed_2d = _parse_hf_router_embeddings([[0.1, 0.2], [0.3, 0.4]], 2)
    parsed_3d = _parse_hf_router_embeddings([[[0.1, 0.2], [0.3, 0.4]]], 1)
    assert parsed_2d is not None and parsed_2d.shape == (2, 2)
    assert parsed_3d is not None and parsed_3d.shape == (1, 2)

    model = SemanticGRUDKT(d_emb=384, d_model=32, d_hidden=64)
    hidden = torch.zeros(model.num_layers, 1, 64)
    prob, next_hidden = model.step_single(vecs[0], 1.0, 12000.0, hidden)
    assert 0.0 <= prob <= 1.0
    assert next_hidden.shape == (model.num_layers, 1, 64)
    mastery, uncertainty = compute_semantic_probe_mastery(model, next_hidden, vecs, n_observed=2)
    assert 0.0 <= mastery <= 1.0
    assert uncertainty > 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        ckpt = save_semantic_gru_dkt(model, tmp_path / "models" / "semantic_gru_dkt.pt")
        loaded = load_semantic_gru_dkt_checkpoint(ckpt)
        assert loaded is not None
        model_path, meta = train_semantic_dkt(
            data_root=tmp_path / "empty_data",
            output_dir=tmp_path / "out",
            d_emb=64,
            d_model=16,
            d_hidden=32,
            epochs=1,
            batch_size=16,
        )
        assert model_path.exists()
        assert meta["model_type"] == "SemanticGRUDKT"
