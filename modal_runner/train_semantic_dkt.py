"""Modal GPU runner for training ClassTwin SemanticGRUDKT (Option A: Math Skills + MCQ).

Prerequisites:
    pip install modal
    modal setup

Upload repo math datasets once to the Modal Volume (optional if using FoundationalASSIST):
    modal volume create classtwin-math-data
    modal volume put classtwin-math-data data/assistments /assistments
    modal volume put classtwin-math-data data/bridge_to_algebra_2006_2007 /bridge_to_algebra_2006_2007

Run training on Modal GPU and download `semantic_gru_dkt.pt` straight to `output/models/`:
    modal run modal_runner/train_semantic_dkt.py --epochs 10 --max-rows 300000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("classtwin-semantic-dkt")

data_volume = modal.Volume.from_name("classtwin-math-data", create_if_missing=True)
output_volume = modal.Volume.from_name("classtwin-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "pyarrow>=14.0.0",
        "scikit-learn>=1.3.0",
        "sentence-transformers>=3.0.0",
        "datasets>=2.18.0",
        "huggingface_hub>=0.24.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "src"),
        remote_path="/root/project/src",
        ignore=["**/__pycache__", "*.pyc"],
    )
)


def _export_foundational_assist_jsonl(target_path: Path, max_rows: int) -> Optional[Path]:
    """Optionally pulls gated `ASSISTments/FoundationalASSIST` from HF if HF_TOKEN is configured."""
    import os

    token = os.environ.get("HF_TOKEN")
    if not token:
        return None
    from datasets import load_dataset

    ds = load_dataset("ASSISTments/FoundationalASSIST", split="train", streaming=True, token=token)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with target_path.open("w", encoding="utf-8") as handle:
        for row in ds:
            if written >= max_rows:
                break
            sid = row.get("student_id") or row.get("user_id")
            q_text = row.get("question_text") or row.get("problem_text") or row.get("skill_name")
            if not sid or not q_text or "correct" not in row:
                continue
            payload = {
                "student_id": str(sid),
                "question_text": str(q_text),
                "is_correct": bool(float(row["correct"]) >= 0.5),
                "elapsed_ms": float(row.get("ms_first_response") or 15000.0),
                "timestamp": row.get("order_id") or written,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
    return target_path if written > 0 else None


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=32768,
    timeout=3600,
    volumes={"/vol_data": data_volume, "/vol_out": output_volume},
)
def train_semantic_dkt_remote(
    model_id: str = "intfloat/multilingual-e5-small",
    epochs: int = 12,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    max_rows: int = 0,
    max_students: Optional[int] = None,
    with_foundational_assist: bool = False,
) -> Tuple[bytes, Dict[str, Any]]:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    sys.path.insert(0, "/root/project/src")
    from classtwin.state_estimation.semantic_trainer import train_semantic_dkt

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Modal] Loading embedding model {model_id} on {device}...")
    encoder = SentenceTransformer(model_id, device=device)
    d_emb = int(encoder.get_sentence_embedding_dimension())

    def embed_batch_gpu(texts: List[str]) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        return encoder.encode(
            prefixed,
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)

    extra_jsonl = None
    if with_foundational_assist:
        extra_jsonl = _export_foundational_assist_jsonl(
            Path("/vol_out/tmp_foundational_assist.jsonl"),
            max_rows=max_rows,
        )

    model_path, meta = train_semantic_dkt(
        data_root=Path("/vol_data"),
        output_dir=Path("/vol_out"),
        embed_batch_fn=embed_batch_gpu,
        d_emb=d_emb,
        d_model=96,
        d_hidden=128,
        num_layers=2,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_rows_per_source=(None if max_rows <= 0 else max_rows),
        max_students=max_students,
        extra_jsonl_path=extra_jsonl,
    )
    meta["embed_model_id"] = model_id
    output_volume.commit()
    return model_path.read_bytes(), meta


def _sync_math_data_to_volume(vol: modal.Volume, local_data_root: Path, force_upload: bool = False) -> None:
    targets = [
        ("dir", local_data_root / "assistments", "/assistments"),
        ("file", local_data_root / "bridge_to_algebra_2006_2007" / "bridge_to_algebra_2006_2007_train.txt", "/bridge_to_algebra_2006_2007/bridge_to_algebra_2006_2007_train.txt"),
        ("file", local_data_root / "bridge_to_algebra_2006_2007" / "bridge_stats.json", "/bridge_to_algebra_2006_2007/bridge_stats.json"),
    ]
    pending = []
    for kind, lpath, rpath in targets:
        if not lpath.exists():
            continue
        exists_remote = False
        if not force_upload:
            try:
                exists_remote = len(vol.listdir(rpath.lstrip("/"))) > 0
            except Exception:
                exists_remote = False
        if not exists_remote:
            pending.append((kind, lpath, rpath))

    if not pending:
        print("[Modal] Dữ liệu Toán đã sẵn sàng trên Volume `classtwin-math-data`.")
        return

    print(f"[Modal] Đang tự động upload {len(pending)} mục dữ liệu Toán lên `classtwin-math-data`...")
    with vol.batch_upload(force=force_upload) as batch:
        for kind, lpath, rpath in pending:
            print(f"  -> {lpath} => {rpath}")
            if kind == "dir":
                batch.put_directory(str(lpath), rpath)
            else:
                batch.put_file(str(lpath), rpath)


@app.local_entrypoint()
def main(
    model_id: str = "intfloat/multilingual-e5-small",
    epochs: int = 12,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    max_rows: int = 0,
    max_students: int = 0,
    with_foundational_assist: bool = False,
    skip_upload: bool = False,
    force_upload: bool = False,
):
    if not skip_upload:
        _sync_math_data_to_volume(data_volume, REPO_ROOT / "data", force_upload=force_upload)

    raw_bytes, meta = train_semantic_dkt_remote.remote(
        model_id=model_id,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_rows=max_rows,
        max_students=max_students or None,
        with_foundational_assist=with_foundational_assist,
    )

    local_model = REPO_ROOT / "output" / "models" / "semantic_gru_dkt.pt"
    local_meta = REPO_ROOT / "output" / "artifacts" / "semantic_metadata.json"
    local_model.parent.mkdir(parents=True, exist_ok=True)
    local_meta.parent.mkdir(parents=True, exist_ok=True)

    local_model.write_bytes(raw_bytes)
    local_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[Modal] Hoàn tất huấn luyện SemanticGRUDKT!")
    print(f"  - Checkpoint đã tải về: {local_model}")
    print(f"  - Metadata:            {local_meta}")
    print(f"  - Metrics:             AUC={meta.get('val_auc')} | ECE={meta.get('val_ece')} | Brier={meta.get('val_brier')}")
