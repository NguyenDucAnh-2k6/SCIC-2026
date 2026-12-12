"""Modal Full-Scale Training & Evaluation Pipeline for ClassTwin (GPU + 64GB RAM).

Chạy toàn bộ quy mô lớn (OOM-safe) cho cả 5 thành phần:
1. Multi-source Preprocessing & Priors (7 bộ dữ liệu)
2. GRU-DKT (toàn bộ 1,521 EdNet Parquet shards ~ 76M tương tác)
3. Semantic-GRU-DKT (100% ASSISTments + 100% Bridge to Algebra + tùy chọn FoundationalASSIST)
4. Offline RL (Discrete CQL Explicit + MaxEnt IRL-CQL trên Digital Twin 32 chiều)
5. Comprehensive Benchmark Evaluation (`evaluation_report.json` + `release_manifest.json`)

Hướng dẫn chạy chi tiết xem tại `modal_runner/README.md`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("classtwin-full-pipeline")

data_volume = modal.Volume.from_name("classtwin-full-data", create_if_missing=True)
output_volume = modal.Volume.from_name("classtwin-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.2.0",
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "pyarrow>=14.0.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "sentence-transformers>=3.0.0",
        "datasets>=2.18.0",
        "huggingface_hub>=0.24.0",
        "pyyaml>=6.0",
        "pydantic>=2.0.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir(
        str(REPO_ROOT / "src"),
        remote_path="/root/project/src",
        ignore=["**/__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "configs"),
        remote_path="/root/project/configs",
    )
)


def _export_foundational_assist_jsonl(target_path: Path, max_rows: int = 500_000) -> Optional[Path]:
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("[Modal] HF_TOKEN chưa được đặt; bỏ qua FoundationalASSIST.")
        return None
    from datasets import load_dataset

    print(f"[Modal] Đang tải tối đa {max_rows:,} dòng từ ASSISTments/FoundationalASSIST...")
    ds = load_dataset("ASSISTments/FoundationalASSIST", split="train", streaming=True, token=token)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with target_path.open("w", encoding="utf-8") as handle:
        for row in ds:
            if max_rows > 0 and written >= max_rows:
                break
            sid = row.get("student_id") or row.get("user_id")
            q_text = row.get("question_text") or row.get("problem_text") or row.get("skill_name")
            if not sid or not q_text or "correct" not in row:
                continue
            handle.write(
                json.dumps(
                    {
                        "student_id": str(sid),
                        "question_text": str(q_text),
                        "is_correct": bool(float(row["correct"]) >= 0.5),
                        "elapsed_ms": float(row.get("ms_first_response") or 15000.0),
                        "timestamp": row.get("order_id") or written,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            written += 1
    print(f"[Modal] Đã ghi {written:,} tương tác FoundationalASSIST vào {target_path}.")
    return target_path if written > 0 else None


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=65536,  # 64 GB RAM chống OOM cho toàn bộ 76M tương tác
    timeout=14400,  # 4 giờ tối đa
    volumes={"/vol_data": data_volume, "/vol_out": output_volume},
)
def run_full_pipeline_remote(
    dkt_epochs: int = 10,
    dkt_batch_size: int = 256,
    num_shards: int = -1,
    semantic_epochs: int = 12,
    semantic_batch_size: int = 128,
    max_math_rows: int = 0,
    policy_episodes: int = 1000,
    policy_steps: int = 25000,
    eval_episodes: int = 25,
    embed_model_id: str = "intfloat/multilingual-e5-small",
    with_foundational_assist: bool = False,
    skip_dkt: bool = False,
    skip_semantic: bool = False,
    skip_policy: bool = False,
    rl_track: str = "both",
    resume: bool = False,
) -> Dict[str, bytes]:
    import shutil
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    sys.path.insert(0, "/root/project/src")

    from classtwin.data.preprocessing import run_multisource_preprocessing
    from classtwin.evaluation.benchmark import run_comprehensive_evaluation
    from classtwin.policies.trainer import train_cql_policy
    from classtwin.state_estimation.semantic_trainer import train_semantic_dkt
    from classtwin.state_estimation.trainer import train_state_estimator
    from classtwin.twin.classroom_env import DEFAULT_MATH_PROBE_SKILLS
    from classtwin.utils.config import load_config
    from classtwin.utils.logging import set_seed
    from classtwin.utils.model_paths import TRACK_SEMANTIC, TRACK_STANDARD

    set_seed(42)
    t_all = time.perf_counter()
    data_root = Path("/vol_data")
    out_dir = Path("/vol_out")
    shards_dir = data_root / "shards"

    cfg = load_config("/root/project/configs/pipeline.yaml")
    cfg.data.data_root = str(data_root)
    cfg.data.shards_dir = str(shards_dir)
    # Clear YAML relative `data/...` overrides so DataOrchestrator resolves all 7 datasets inside `/vol_data`
    cfg.data.datasets = {}

    print("=================================================================")
    print("  CLASSTWIN MODAL FULL-SCALE TRAINING & EVALUATION (GPU + 64GB)  ")
    print("=================================================================")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Migrate any legacy flat checkpoints into gru_standard/ and semantic_gru/
    models_root = out_dir / "models"
    std_dir = models_root / TRACK_STANDARD
    sem_dir = models_root / TRACK_SEMANTIC
    std_dir.mkdir(parents=True, exist_ok=True)
    sem_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("gru_dkt.pt", "cql_policy.pt", "irl_cql_policy.pt", "latent_reward_net.pt"):
        flat_f = models_root / fname
        if flat_f.exists() and not (std_dir / fname).exists():
            shutil.move(str(flat_f), str(std_dir / fname))
            print(f"[Migrate] Moved {fname} -> models/{TRACK_STANDARD}/{fname}")
    flat_sem = models_root / "semantic_gru_dkt.pt"
    if flat_sem.exists() and not (sem_dir / "semantic_gru_dkt.pt").exists():
        shutil.move(str(flat_sem), str(sem_dir / "semantic_gru_dkt.pt"))
        print(f"[Migrate] Moved semantic_gru_dkt.pt -> models/{TRACK_SEMANTIC}/semantic_gru_dkt.pt")

    # 1. Multi-source Preprocessing (reuses existing shards if uploaded)
    run_multisource_preprocessing(cfg=cfg, force=False)
    output_volume.commit()

    # 2. Classic GRU-DKT over ALL 1,521 EdNet Shards (~76M interactions)
    est_meta: Dict[str, Any] = {}
    dkt_ckpt_file = std_dir / "gru_dkt.pt"
    if resume and dkt_ckpt_file.exists() and not skip_dkt:
        print(f"[RESUME HIT] Đã có checkpoint {dkt_ckpt_file}, bỏ qua train lại GRU-DKT.")
        est_meta_file = out_dir / "artifacts" / "estimator_metadata.json"
        if est_meta_file.exists():
            est_meta = json.loads(est_meta_file.read_text(encoding="utf-8"))
        skip_dkt = True
    if not skip_dkt:
        shards_arg = None if num_shards <= 0 else num_shards
        _, est_meta = train_state_estimator(
            cfg=cfg,
            output_dir=out_dir,
            epochs=dkt_epochs,
            shards_dir=shards_dir,
            num_shards=shards_arg,
            batch_size=dkt_batch_size,
        )
        output_volume.commit()
        print("[Modal] Checkpoint GRU-DKT đã lưu & commit lên Volume.")

    # 3. Semantic-GRU-DKT over 100% ASSISTments + 100% Bridge to Algebra
    sem_meta: Dict[str, Any] = {}
    sem_ckpt_file = sem_dir / "semantic_gru_dkt.pt"
    encoder = None
    if resume and sem_ckpt_file.exists() and not skip_semantic:
        print(f"[RESUME HIT] Đã có checkpoint {sem_ckpt_file}, bỏ qua train lại Semantic-GRU-DKT.")
        sem_meta_file = out_dir / "artifacts" / "semantic_metadata.json"
        if sem_meta_file.exists():
            sem_meta = json.loads(sem_meta_file.read_text(encoding="utf-8"))
        skip_semantic = True
    if not skip_semantic:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = SentenceTransformer(embed_model_id, device=device)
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
            extra_jsonl = _export_foundational_assist_jsonl(out_dir / "tmp_foundational_assist.jsonl")

        _, sem_meta = train_semantic_dkt(
            data_root=data_root,
            output_dir=out_dir,
            embed_batch_fn=embed_batch_gpu,
            d_emb=d_emb,
            d_model=96,
            d_hidden=128,
            num_layers=2,
            epochs=semantic_epochs,
            batch_size=semantic_batch_size,
            max_rows_per_source=(None if max_math_rows <= 0 else max_math_rows),
            extra_jsonl_path=extra_jsonl,
        )
        sem_meta["embed_model_id"] = embed_model_id
        output_volume.commit()
        print("[Modal] Checkpoint Semantic-GRU-DKT đã lưu & commit lên Volume.")

    # 4. Offline RL: Discrete CQL (Explicit) & MaxEnt IRL-CQL across both tracks
    policy_metas: Dict[str, Any] = {}
    if not skip_policy:
        target_tracks = [TRACK_SEMANTIC, TRACK_STANDARD] if rl_track == "both" else [rl_track]
        semantic_probe_embs = None
        if TRACK_SEMANTIC in target_tracks and sem_ckpt_file.exists():
            if encoder is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                encoder = SentenceTransformer(embed_model_id, device=device)
            semantic_probe_embs = encoder.encode(
                [f"passage: {t}" for t in DEFAULT_MATH_PROBE_SKILLS],
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)

        for track_name in target_tracks:
            track_dir = models_root / track_name
            for r_mode, fname in (("explicit", "cql_policy.pt"), ("irl", "irl_cql_policy.pt")):
                ckpt_p = track_dir / fname
                if resume and ckpt_p.exists():
                    print(f"[RESUME HIT] Đã có checkpoint {ckpt_p}, bỏ qua {track_name}/{r_mode}.")
                    continue
                _, p_meta = train_cql_policy(
                    cfg=cfg,
                    output_dir=out_dir,
                    episodes=policy_episodes,
                    train_steps=policy_steps,
                    reward_mode=r_mode,
                    data_root=data_root,
                    use_cache=True,
                    estimator_track=track_name,
                    semantic_probe_embs=(semantic_probe_embs if track_name == TRACK_SEMANTIC else None),
                )
                policy_metas[f"{track_name}_{r_mode}"] = p_meta
                output_volume.commit()
        print("[Modal] Đã hoàn tất lưu & commit các checkpoints RL cho semantic_gru & gru_standard.")

    # 5. Comprehensive Benchmark Evaluation
    report = run_comprehensive_evaluation(
        output_dir=out_dir,
        num_episodes=eval_episodes,
        d_state=getattr(cfg.policy, "d_state", 32),
        data_root=data_root,
    )

    manifest = {
        "release_id": f"classtwin_modal_{int(time.time())}",
        "project": "ClassTwin - SCIC 2026",
        "elapsed_seconds": round(time.perf_counter() - t_all, 1),
        "modules": {
            "state_estimator": est_meta,
            "semantic_estimator": sem_meta,
            "policies": policy_metas,
        },
        "evaluation_summary": report,
    }
    (out_dir / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    output_volume.commit()

    print("\n================ EVALUATION SUMMARY ================")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    # Package checkpoints & artifacts from both model tracks to download back to local `output/`
    bundle: Dict[str, bytes] = {}
    collect_files = [
        f"models/{TRACK_STANDARD}/gru_dkt.pt",
        f"models/{TRACK_STANDARD}/cql_policy.pt",
        f"models/{TRACK_STANDARD}/irl_cql_policy.pt",
        f"models/{TRACK_STANDARD}/latent_reward_net.pt",
        f"models/{TRACK_SEMANTIC}/semantic_gru_dkt.pt",
        f"models/{TRACK_SEMANTIC}/cql_policy.pt",
        f"models/{TRACK_SEMANTIC}/irl_cql_policy.pt",
        f"models/{TRACK_SEMANTIC}/latent_reward_net.pt",
        "artifacts/vocab.json",
        "artifacts/estimator_metadata.json",
        "artifacts/semantic_metadata.json",
        f"artifacts/policy_{TRACK_STANDARD}_metadata.json",
        f"artifacts/policy_{TRACK_SEMANTIC}_metadata.json",
        "artifacts/policy_metadata.json",
        "artifacts/evaluation_report.json",
        "release_manifest.json",
    ]
    for rel in collect_files:
        fpath = out_dir / rel
        if fpath.exists():
            bundle[rel] = fpath.read_bytes()
    return bundle


def _remote_has_files(vol: modal.Volume, remote_path: str) -> bool:
    try:
        return len(vol.listdir(remote_path)) > 0
    except Exception:
        return False


def _sync_local_data_to_volume(
    vol: modal.Volume,
    local_data_root: Path,
    skip_dkt: bool = False,
    force_upload: bool = False,
    upload_full_raw: bool = False,
) -> None:
    """Automatically uploads required datasets from local `data/` to Modal Volume if missing."""
    tasks: List[tuple[str, Path, str]] = []  # (kind: dir|file|wearables30, local_path, remote_path)

    if not skip_dkt:
        for split in ("train", "val"):
            p = local_data_root / "shards" / split
            if p.exists():
                tasks.append(("dir", p, f"/shards/{split}"))

    asst = local_data_root / "assistments"
    if asst.exists():
        tasks.append(("dir", asst, "/assistments"))

    bta_train = local_data_root / "bridge_to_algebra_2006_2007" / "bridge_to_algebra_2006_2007_train.txt"
    bta_stats = local_data_root / "bridge_to_algebra_2006_2007" / "bridge_stats.json"
    if bta_train.exists():
        tasks.append(("file", bta_train, "/bridge_to_algebra_2006_2007/bridge_to_algebra_2006_2007_train.txt"))
    if bta_stats.exists():
        tasks.append(("file", bta_stats, "/bridge_to_algebra_2006_2007/bridge_stats.json"))

    if upload_full_raw:
        for folder in ("assistments_affect", "oulad", "in_gauge_engage/class_wearable_data"):
            p = local_data_root / folder
            if p.exists():
                tasks.append(("dir", p, f"/{folder}"))
    else:
        affect_stats = local_data_root / "assistments_affect" / "affect_stats.json"
        if affect_stats.exists():
            tasks.append(("file", affect_stats, "/assistments_affect/affect_stats.json"))
        elif (local_data_root / "assistments_affect").exists():
            tasks.append(("dir", local_data_root / "assistments_affect", "/assistments_affect"))

        oulad_stats = local_data_root / "oulad" / "oulad_stats.json"
        if oulad_stats.exists():
            tasks.append(("file", oulad_stats, "/oulad/oulad_stats.json"))
        elif (local_data_root / "oulad").exists():
            tasks.append(("dir", local_data_root / "oulad", "/oulad"))

        wearables = local_data_root / "in_gauge_engage" / "class_wearable_data"
        if wearables.exists():
            tasks.append(("wearables30", wearables, "/in_gauge_engage/class_wearable_data"))

    for folder in ("in_gauge_engage/longitudinal", "sociopatterns"):
        p = local_data_root / folder
        if p.exists():
            tasks.append(("dir", p, f"/{folder}"))

    pending = [
        item
        for item in tasks
        if force_upload or not _remote_has_files(vol, item[2].lstrip("/"))
    ]
    if not pending:
        print("[Modal] Toàn bộ dữ liệu cần thiết đã có sẵn trên Volume `classtwin-full-data`. Bỏ qua upload!")
        return

    print(f"[Modal] Phát hiện {len(pending)} mục dữ liệu chưa có trên Volume `classtwin-full-data`. Đang tự động upload...")
    with vol.batch_upload(force=force_upload) as batch:
        for idx, (kind, local_path, remote_path) in enumerate(pending, 1):
            print(f"  [{idx}/{len(pending)}] Đang đẩy {local_path} => {remote_path} ...")
            if kind == "dir":
                batch.put_directory(str(local_path), remote_path)
            elif kind == "file":
                batch.put_file(str(local_path), remote_path)
            elif kind == "wearables30":
                # WearableTelemetryExtractor samples up to 30 student dirs; skip the unused ~11.4 GB remainder
                selected = 0
                for class_dir in sorted(local_path.iterdir()):
                    if not class_dir.is_dir():
                        continue
                    for s_dir in sorted(class_dir.iterdir()):
                        if not s_dir.is_dir():
                            continue
                        batch.put_directory(str(s_dir), f"{remote_path}/{class_dir.name}/{s_dir.name}")
                        selected += 1
                        if selected >= 30:
                            break
                    if selected >= 30:
                        break
    print("[Modal] Hoàn tất upload dữ liệu lên Volume! Bắt đầu chạy Training trên GPU...")


@app.local_entrypoint()
def main(
    dkt_epochs: int = 10,
    dkt_batch_size: int = 256,
    num_shards: int = -1,
    semantic_epochs: int = 12,
    semantic_batch_size: int = 128,
    max_math_rows: int = 0,
    policy_episodes: int = 1000,
    policy_steps: int = 25000,
    eval_episodes: int = 25,
    embed_model_id: str = "intfloat/multilingual-e5-small",
    with_foundational_assist: bool = False,
    skip_dkt: bool = False,
    skip_semantic: bool = False,
    skip_policy: bool = False,
    rl_track: str = "both",
    resume: bool = False,
    skip_upload: bool = False,
    force_upload: bool = False,
    upload_full_raw: bool = False,
):
    if not skip_upload:
        _sync_local_data_to_volume(
            vol=data_volume,
            local_data_root=REPO_ROOT / "data",
            skip_dkt=skip_dkt,
            force_upload=force_upload,
            upload_full_raw=upload_full_raw,
        )

    bundle = run_full_pipeline_remote.remote(
        dkt_epochs=dkt_epochs,
        dkt_batch_size=dkt_batch_size,
        num_shards=num_shards,
        semantic_epochs=semantic_epochs,
        semantic_batch_size=semantic_batch_size,
        max_math_rows=max_math_rows,
        policy_episodes=policy_episodes,
        policy_steps=policy_steps,
        eval_episodes=eval_episodes,
        embed_model_id=embed_model_id,
        with_foundational_assist=with_foundational_assist,
        skip_dkt=skip_dkt,
        skip_semantic=skip_semantic,
        skip_policy=skip_policy,
        rl_track=rl_track,
        resume=resume,
    )

    out_local = REPO_ROOT / "output"
    for rel, raw_bytes in bundle.items():
        dest = out_local / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw_bytes)
        print(f"[Downloaded] {dest} ({len(raw_bytes) / 1024:.1f} KB)")

    print("\n[DONE] Toàn bộ checkpoints, artifacts và báo cáo đánh giá đã tải về thư mục `output/`.")
