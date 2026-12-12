"""Training and calibration pipeline for SemanticGRUDKT (Option A: Math Skills + MCQ).

OOM-safe streaming loader for full-scale math datasets in ClassTwin:
- ASSISTments Skill Builder (`skill_name`, `answer_type`, `correct`, `ms_first_response`)
- Bridge to Algebra (`Problem Hierarchy`, `Step Name`, `KC(SubSkills)`, `Correct First Attempt`, `Step Duration (sec)`)
- Optional extra JSONL math MCQ tracks (e.g. XES3G5M / FoundationalASSIST exports)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..utils.logging import get_logger
from .calibration import compute_brier, compute_ece
from .semantic_embedder import DEFAULT_EMBED_DIM, SemanticEmbedder
from .semantic_gru_dkt import SemanticGRUDKT, save_semantic_gru_dkt

logger = get_logger("classtwin.state_estimation.semantic_trainer")


def load_math_sequences(
    data_root: Path,
    max_rows_per_source: Optional[int] = None,
    max_students: Optional[int] = None,
    min_seq_len: int = 3,
    max_seq_len: int = 200,
    extra_jsonl_path: Optional[Path] = None,
) -> Tuple[List[str], List[np.ndarray], Dict[str, int]]:
    """Streams math datasets into `(unique_texts, compacted_student_arrays, source_counts)`.

    Interning text descriptions into integer IDs and compacting each student's
    chronological sequence into an `N x 3` array avoids OOM even when loading
    100% of Bridge to Algebra (~3.6M+ rows) and ASSISTments (~525K rows).
    """
    text_to_idx: Dict[str, int] = {}
    unique_texts: List[str] = []

    def intern_text(desc: str) -> int:
        idx = text_to_idx.get(desc)
        if idx is None:
            idx = len(unique_texts)
            text_to_idx[desc] = idx
            unique_texts.append(desc)
        return idx

    # student_id -> list of (sort_key, text_idx, is_correct, elapsed_ms)
    student_events: Dict[str, List[Tuple[Any, int, float, float]]] = {}
    counts = {"assistments": 0, "bridge_to_algebra": 0, "extra_jsonl": 0}
    row_limit = None if (max_rows_per_source is None or max_rows_per_source <= 0) else int(max_rows_per_source)

    assist_path = Path(data_root) / "assistments" / "ASSISTments_skill_builder_data.csv"
    if assist_path.exists():
        logger.info(f"Streaming math skill sequences from {assist_path} (limit={row_limit or 'ALL'})...")
        cols = ["order_id", "user_id", "correct", "ms_first_response", "skill_name", "answer_type"]
        reader = pd.read_csv(
            assist_path,
            usecols=cols,
            nrows=row_limit,
            chunksize=200_000,
            low_memory=False,
        )
        for chunk in tqdm(reader, desc="Loading ASSISTments chunks", unit="chunk"):
            chunk = chunk.dropna(subset=["user_id", "correct", "skill_name"])
            for row in chunk.itertuples(index=False):
                skill = str(row.skill_name).strip()
                if not skill:
                    continue
                atype = str(row.answer_type).strip() if pd.notna(row.answer_type) else "math"
                t_idx = intern_text(f"Math ({atype}): {skill}")
                sid = f"asst_{int(row.user_id)}"
                elapsed = max(500.0, float(row.ms_first_response)) if pd.notna(row.ms_first_response) else 15000.0
                corr = 1.0 if float(row.correct) >= 0.5 else 0.0
                order_val = int(row.order_id) if pd.notna(row.order_id) else counts["assistments"]
                student_events.setdefault(sid, []).append((order_val, t_idx, corr, elapsed))
                counts["assistments"] += 1

    bridge_path = Path(data_root) / "bridge_to_algebra_2006_2007" / "bridge_to_algebra_2006_2007_train.txt"
    if bridge_path.exists():
        logger.info(f"Streaming algebra step sequences from {bridge_path} (limit={row_limit or 'ALL'})...")
        use_cols = [
            "Anon Student Id",
            "Problem Hierarchy",
            "Step Name",
            "Step Start Time",
            "Step Duration (sec)",
            "Correct First Attempt",
            "KC(SubSkills)",
        ]
        reader_b = pd.read_csv(
            bridge_path,
            sep="\t",
            usecols=use_cols,
            nrows=row_limit,
            chunksize=250_000,
            low_memory=False,
        )
        for chunk in tqdm(reader_b, desc="Loading Bridge to Algebra chunks", unit="chunk"):
            chunk = chunk.dropna(subset=["Anon Student Id", "Correct First Attempt"])
            for row in chunk.itertuples(index=False):
                sid_raw = str(getattr(row, "_0")).strip()
                hierarchy = str(getattr(row, "_1") or "").strip()
                step_name = str(getattr(row, "_2") or "").strip()
                start_ts = str(getattr(row, "_3") or f"{counts['bridge_to_algebra']:010d}")
                dur_s = getattr(row, "_4")
                cfa = getattr(row, "_5")
                kc = str(getattr(row, "_6") or "").strip()
                parts = [
                    p
                    for p in (
                        hierarchy,
                        f"Skill: {kc}" if kc and kc != "nan" else "",
                        f"Step: {step_name}" if step_name else "",
                    )
                    if p
                ]
                t_idx = intern_text("Algebra | " + " | ".join(parts) if parts else "Algebra step")
                elapsed = max(500.0, float(dur_s) * 1000.0) if pd.notna(dur_s) else 15000.0
                corr = 1.0 if float(cfa) >= 0.5 else 0.0
                student_events.setdefault(f"bridge_{sid_raw}", []).append((start_ts, t_idx, corr, elapsed))
                counts["bridge_to_algebra"] += 1

    if extra_jsonl_path and Path(extra_jsonl_path).exists():
        logger.info(f"Streaming extra math MCQ tracks from {extra_jsonl_path}...")
        with Path(extra_jsonl_path).open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(tqdm(handle, desc="Loading extra JSONL", unit="row")):
                if row_limit and counts["extra_jsonl"] >= row_limit:
                    break
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(rec.get("student_id") or "").strip()
                desc = str(rec.get("question_text") or rec.get("skill_text") or "").strip()
                if not sid or not desc or "is_correct" not in rec:
                    continue
                t_idx = intern_text(desc)
                ts_val = rec.get("timestamp", idx)
                elapsed = max(500.0, float(rec.get("elapsed_ms", 15000.0)))
                corr = 1.0 if bool(rec["is_correct"]) else 0.0
                student_events.setdefault(f"extra_{sid}", []).append((ts_val, t_idx, corr, elapsed))
                counts["extra_jsonl"] += 1

    packed_sequences: List[np.ndarray] = []
    # Split long student tracks into windows of `max_seq_len` so no interaction is dropped
    for sid in list(student_events.keys()):
        events = student_events.pop(sid)
        events.sort(key=lambda item: item[0])
        for start in range(0, len(events), max_seq_len):
            win = events[start : start + max_seq_len]
            if len(win) >= min_seq_len:
                arr = np.asarray(
                    [(t_idx, corr, math.log1p(max(0.0, el))) for _, t_idx, corr, el in win],
                    dtype=np.float32,
                )
                packed_sequences.append(arr)
        if max_students and len(packed_sequences) >= max_students:
            break

    if not packed_sequences:
        logger.warning("No real math text/skill sequences found; synthesizing math fallback tracks for testing.")
        synth_skills = [
            "Math (algebra): Linear Equations One Variable",
            "Math (algebra): Distributive Property and Like Terms",
            "Math (algebra): Solving Two-Step Equations",
            "Math (percent): Percent Of Number",
            "Math (fractions): Equivalent Fractions",
            "Math (geometry): Area of Triangle and Rectangle",
        ]
        for s_idx in range(60):
            ability = (s_idx % 5) / 4.0
            rows = []
            for t in range(24):
                sk_idx = intern_text(synth_skills[(t + s_idx) % len(synth_skills)])
                prob = 0.35 + 0.45 * ability + (0.08 if t > 12 else 0.0)
                corr = 1.0 if ((s_idx + t) % 10) / 10.0 < prob else 0.0
                rows.append((sk_idx, corr, math.log1p(10000.0 + (t % 6) * 2500.0)))
            packed_sequences.append(np.asarray(rows, dtype=np.float32))

    logger.info(
        f"Prepared {len(packed_sequences):,} math sequence windows across {len(unique_texts):,} unique skills/questions "
        f"(assistments={counts['assistments']:,}, bridge={counts['bridge_to_algebra']:,}, extra={counts['extra_jsonl']:,})."
    )
    return unique_texts, packed_sequences, counts


class CompactSemanticDataset(Dataset):
    """Stores flattened 1D arrays `(q_idx, resp, elapsed_log)` for OOM-safe training."""

    def __init__(self, packed_sequences: List[np.ndarray], max_seq_len: int = 200):
        self.max_seq_len = max_seq_len
        total = sum(len(s) for s in packed_sequences)
        self.all_q = torch.empty(total, dtype=torch.int32)
        self.all_y = torch.empty(total, dtype=torch.float32)
        self.all_el = torch.empty(total, dtype=torch.float32)
        self.starts = np.empty(len(packed_sequences), dtype=np.int64)
        self.lengths = np.empty(len(packed_sequences), dtype=np.int32)

        cursor = 0
        for i, seq in enumerate(packed_sequences):
            n = len(seq)
            self.starts[i] = cursor
            self.lengths[i] = n
            self.all_q[cursor : cursor + n] = torch.from_numpy(seq[:, 0].astype(np.int32))
            self.all_y[cursor : cursor + n] = torch.from_numpy(seq[:, 1])
            self.all_el[cursor : cursor + n] = torch.from_numpy(seq[:, 2])
            cursor += n

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = int(self.starts[idx])
        n = min(int(self.lengths[idx]), self.max_seq_len)
        return self.all_q[s : s + n].long(), self.all_y[s : s + n], self.all_el[s : s + n]


def make_semantic_collate(emb_matrix: torch.Tensor):
    d_emb = emb_matrix.shape[1]

    def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
        max_len = max(len(item[0]) - 1 for item in batch)
        bsz = len(batch)
        q_in = torch.zeros((bsz, max_len, d_emb), dtype=torch.float32)
        resp_in = torch.zeros((bsz, max_len), dtype=torch.float32)
        el_in = torch.zeros((bsz, max_len), dtype=torch.float32)
        q_tgt = torch.zeros((bsz, max_len, d_emb), dtype=torch.float32)
        y_tgt = torch.zeros((bsz, max_len), dtype=torch.float32)
        mask = torch.zeros((bsz, max_len), dtype=torch.float32)

        for b_idx, (q_slice, y_slice, el_slice) in enumerate(batch):
            steps = len(q_slice) - 1
            if steps <= 0:
                continue
            q_in[b_idx, :steps] = emb_matrix[q_slice[:steps]]
            resp_in[b_idx, :steps] = y_slice[:steps]
            el_in[b_idx, :steps] = el_slice[:steps]
            q_tgt[b_idx, :steps] = emb_matrix[q_slice[1 : steps + 1]]
            y_tgt[b_idx, :steps] = y_slice[1 : steps + 1]
            mask[b_idx, :steps] = 1.0
        return q_in, resp_in, el_in, q_tgt, y_tgt, mask

    return collate_fn


def _evaluate_semantic_loader(
    model: SemanticGRUDKT,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float, float]:
    model.eval()
    val_loss_sum, val_tokens = 0.0, 0
    val_probs, val_labels = [], []
    with torch.no_grad():
        for q_in, resp_in, el_in, q_tgt, y_tgt, mask in tqdm(loader, desc="SemanticDKT Validation", leave=False):
            q_in = q_in.to(device, non_blocking=True)
            resp_in = resp_in.to(device, non_blocking=True)
            el_in = el_in.to(device, non_blocking=True)
            q_tgt = q_tgt.to(device, non_blocking=True)
            y_tgt = y_tgt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            logits, _ = model(q_in, resp_in, el_in, target_embs=q_tgt)
            raw_loss = criterion(logits, y_tgt)
            val_loss_sum += float((raw_loss * mask).sum().item())
            val_tokens += int(mask.sum().item())

            probs = torch.sigmoid(logits)
            m_bool = mask.bool()
            val_probs.extend(probs[m_bool].cpu().numpy().tolist())
            val_labels.extend(y_tgt[m_bool].cpu().numpy().tolist())

    avg_val_loss = val_loss_sum / max(1, val_tokens)
    ece_val, brier_val, auc_val = 0.0, 0.0, 0.5
    if val_probs:
        probs_arr = np.asarray(val_probs, dtype=np.float32)
        labels_arr = np.asarray(val_labels, dtype=np.float32)
        ece_val = float(compute_ece(probs_arr, labels_arr))
        brier_val = float(compute_brier(probs_arr, labels_arr))
        if len(np.unique(labels_arr)) > 1:
            auc_val = float(roc_auc_score(labels_arr, probs_arr))
    return avg_val_loss, auc_val, ece_val, brier_val


def train_semantic_dkt(
    data_root: Path = Path("data"),
    output_dir: Path = Path("output"),
    embed_batch_fn: Optional[Callable[[List[str]], np.ndarray]] = None,
    d_emb: int = DEFAULT_EMBED_DIM,
    d_model: int = 96,
    d_hidden: int = 128,
    num_layers: int = 2,
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    max_rows_per_source: Optional[int] = None,
    max_students: Optional[int] = None,
    extra_jsonl_path: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Trains and calibrates SemanticGRUDKT over math skills and MCQ prompts."""
    unique_texts, packed_seqs, source_counts = load_math_sequences(
        data_root=data_root,
        max_rows_per_source=max_rows_per_source,
        max_students=max_students,
        extra_jsonl_path=extra_jsonl_path,
    )

    logger.info(f"Embedding {len(unique_texts):,} unique math skill/question texts...")
    if embed_batch_fn is not None:
        emb_matrix = np.asarray(embed_batch_fn(unique_texts), dtype=np.float32)
    else:
        embedder = SemanticEmbedder(dim=d_emb)
        chunks: List[np.ndarray] = []
        for start in tqdm(range(0, len(unique_texts), 64), desc="Embedding unique math texts", unit="batch"):
            vecs, _ = embedder.embed_texts(unique_texts[start : start + 64], prefix="passage: ")
            chunks.append(vecs)
        emb_matrix = np.vstack(chunks).astype(np.float32)

    actual_dim = int(emb_matrix.shape[1])
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(packed_seqs))
    split_idx = max(1, int(0.85 * len(packed_seqs)))
    train_seqs = [packed_seqs[i] for i in perm[:split_idx]]
    val_seqs = [packed_seqs[i] for i in (perm[split_idx:] if split_idx < len(packed_seqs) else perm[-max(1, len(packed_seqs) // 5) :])]
    del packed_seqs

    emb_tensor = torch.from_numpy(emb_matrix)
    collate_fn = make_semantic_collate(emb_tensor)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        CompactSemanticDataset(train_seqs),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        CompactSemanticDataset(val_seqs),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=pin_mem,
    )

    model = SemanticGRUDKT(
        d_emb=actual_dim,
        d_model=d_model,
        d_hidden=d_hidden,
        num_layers=num_layers,
    ).to(device)
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)

    t0 = time.perf_counter()
    model_path = Path(output_dir) / "models" / "semantic_gru" / "semantic_gru_dkt.pt"
    best_auc = -1.0
    best_metrics = {"loss": 0.0, "val_loss": 0.0, "ece": 0.0, "brier": 0.0, "auc": 0.5}

    logger.info(
        f"Training SemanticGRUDKT (d_emb={actual_dim}, d_model={d_model}, d_hidden={d_hidden}, layers={num_layers}) "
        f"for {epochs} epochs on {device}..."
    )
    for ep in range(epochs):
        model.train()
        running_loss, total_tokens = 0.0, 0
        pbar = tqdm(train_loader, desc=f"SemanticDKT Epoch {ep + 1}/{epochs}", unit="batch", leave=True)
        for batch_idx, (q_in, resp_in, el_in, q_tgt, y_tgt, mask) in enumerate(pbar):
            q_in = q_in.to(device, non_blocking=True)
            resp_in = resp_in.to(device, non_blocking=True)
            el_in = el_in.to(device, non_blocking=True)
            q_tgt = q_tgt.to(device, non_blocking=True)
            y_tgt = y_tgt.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, _ = model(q_in, resp_in, el_in, target_embs=q_tgt)
            raw_loss = criterion(logits, y_tgt)
            loss = (raw_loss * mask).sum() / (mask.sum() + 1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            running_loss += float(loss.item())
            total_tokens += int(mask.sum().item())
            pbar.set_postfix({"loss": f"{running_loss / (batch_idx + 1):.4f}", "toks": f"{total_tokens:,}"})

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_loss, auc_val, ece_val, brier_val = _evaluate_semantic_loader(model, val_loader, criterion, device)
        logger.info(
            f"Epoch {ep + 1}/{epochs} | TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | "
            f"AUC={auc_val:.4f} | ECE={ece_val:.4f} | Brier={brier_val:.4f}"
        )

        if auc_val >= best_auc:
            best_auc = auc_val
            best_metrics = {
                "loss": train_loss,
                "val_loss": val_loss,
                "ece": ece_val,
                "brier": brier_val,
                "auc": auc_val,
            }
            save_semantic_gru_dkt(model.cpu(), model_path, extra_meta={"epoch": ep + 1, **best_metrics})
            model.to(device)

    meta: Dict[str, Any] = {
        "model_type": "SemanticGRUDKT",
        "d_emb": actual_dim,
        "d_model": d_model,
        "d_hidden": d_hidden,
        "num_layers": num_layers,
        "epochs": epochs,
        "num_unique_skills_or_questions": len(unique_texts),
        "num_sequences": len(train_seqs) + len(val_seqs),
        "source_counts": source_counts,
        "train_loss": round(best_metrics["loss"], 4),
        "val_loss": round(best_metrics["val_loss"], 4),
        "val_ece": round(best_metrics["ece"], 4),
        "val_brier": round(best_metrics["brier"], 4),
        "val_auc": round(best_metrics["auc"], 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if not model_path.exists():
        save_semantic_gru_dkt(model.cpu(), model_path, extra_meta=meta)

    artifacts_dir = Path(output_dir) / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with (artifacts_dir / "semantic_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)

    logger.info(
        f"Saved best SemanticGRUDKT to {model_path} "
        f"(AUC={meta['val_auc']:.4f}, ECE={meta['val_ece']:.4f}, Brier={meta['val_brier']:.4f})"
    )
    return model_path, meta
