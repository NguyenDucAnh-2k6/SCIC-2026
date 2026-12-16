# Hướng Dẫn Sử Dụng Thư Viện `classtwin` (Inference & Finetuning)

Tài liệu này hướng dẫn đội ngũ phát triển và tích hợp sử dụng thư viện Python `classtwin` (package `src/classtwin/`) cùng hệ thống REST API đi kèm cho cả hai nhu cầu: **Inference (suy luận thời gian thực)** và **Finetuning / Training lại mô hình**.

> **Bộ tệp CSV dữ liệu mẫu hoàn chỉnh (điều kiện thu thập đầy đủ tất cả các trường):**
> 1. **[`demo_inputs/1_inference_lms_events_full.csv`](./demo_inputs/1_inference_lms_events_full.csv)**: Bảng log tương tác từng học viên (`quiz_answer`, `step_feedback`, hành vi chuột, video, cảm xúc Baker-Ryan, vòng đeo E4) để **Inference DKT & đồng bộ Digital Twin**.
> 2. **[`demo_inputs/2_inference_classroom_32d_state_full.csv`](./demo_inputs/2_inference_classroom_32d_state_full.csv)**: Bảng vector trạng thái lớp học **đủ 32 chiều chuẩn hóa** qua từng mốc tiết học để **Inference Offline RL (`DiscreteCQL` / `MaxEnt IRL`)**.
> 3. **[`demo_inputs/3_finetuning_dkt_interactions_full.csv`](./demo_inputs/3_finetuning_dkt_interactions_full.csv)**: Bảng chuỗi giải toán chuẩn hóa (LMS + ASSISTments + Bridge to Algebra + EdNet) để **Finetuning `SemanticGRUDKT` / `GRUDKT`**.
> 4. **[`demo_inputs/4_finetuning_rl_transitions_32d.csv`](./demo_inputs/4_finetuning_rl_transitions_32d.csv)**: Bảng tuple chuyển trạng thái `(s_t, a_t, r_t, s_{t+1}, duration_s, done, next_valid_action_mask)` để **Finetuning `DiscreteCQL` & `MaxEnt IRL`**.
> 5. **[`classtwin_input_schema_demo.csv`](./classtwin_input_schema_demo.csv)**: Từ điển giải thích chi tiết ý nghĩa, phạm vi giá trị, aliases và prior bù khuyết của từng trường.

---

## 1. Cài đặt & Cấu trúc mô hình

### Cài đặt package ở chế độ editable
```bash
pip install -e .
```

### Cấu trúc thư mục checkpoint (`output/models/`)
Hệ thống tự động quản lý qua [`resolve_twin_model_bundle`](../src/classtwin/utils/model_paths.py):
- `output/models/semantic_gru/` *(Nhánh chính / Mặc định)*:
  - `semantic_gru_dkt.pt`: Mạng `SemanticGRUDKT` (2 lớp GRU, `d_emb=384`, `d_model=96`, `d_hidden=128`, train trên ASSISTments + Bridge to Algebra).
  - `cql_policy.pt`: Chính sách `DiscreteCQL` (hàm thưởng đa mục tiêu tường minh).
  - `irl_cql_policy.pt` & `latent_reward_net.pt`: Chính sách `MaxEnt IRL + CQL` (học hàm thưởng ẩn từ chuyên gia).
- `output/models/gru_standard/` *(Nhánh dự phòng EdNet)*:
  - `gru_dkt.pt` + bộ RL (`cql_policy.pt`, `irl_cql_policy.pt`, `latent_reward_net.pt`) tương ứng.

### Biến môi trường cần thiết cho Embedding ngữ nghĩa 384D
- `CLASSTWIN_EMBED_URL`: URL endpoint `/embed` trên Modal (`modal deploy modal_runner/embed_service.py`), chạy `intfloat/multilingual-e5-small`.
- `HF_TOKEN`: *(Tùy chọn)* Token Hugging Face để dùng Serverless Inference Router khi chưa cấu hình `CLASSTWIN_EMBED_URL`.
- Nếu cả hai không khả dụng, `SemanticEmbedder` tự fallback về `hash_fallback` (vẫn trả đủ vector 384D để không lỗi runtime, nhưng độ chính xác chuyển giao thấp hơn embedding thật).

---

## 2. Inference — Tích hợp Suy luận Thời gian Thực

Thư viện hỗ trợ **chịu lỗi thiếu dữ liệu (`Missing Feature Tolerance`)**: nếu ứng dụng tích hợp không có vòng đeo sinh lý (Empatica E4), cảm biến phòng học (In-Gauge) hay đồ thị tiếp xúc (SocioPatterns), `build_state_vector()` tự động bù bằng **priors thực nghiệm từ 7 bộ dataset**.

### Cách 1: Nhúng trực tiếp bằng Python SDK

#### A. Ước lượng năng lực học viên qua `SemanticGRUDKT` (Zero-shot trên đề mới)
```python
from pathlib import Path
import torch
from classtwin.state_estimation.semantic_embedder import (
    SemanticEmbedder,
    build_question_semantic_text,
)
from classtwin.state_estimation.semantic_gru_dkt import (
    load_semantic_gru_dkt_checkpoint,
    compute_semantic_probe_mastery,
)

# 1. Nạp model & embedder 384D
sem_dkt = load_semantic_gru_dkt_checkpoint(Path("output/models/semantic_gru/semantic_gru_dkt.pt"))
embedder = SemanticEmbedder(dim=sem_dkt.d_emb)

# 2. Vector hóa câu hỏi vừa làm & bộ câu hỏi chuẩn hóa của bài
q_text = build_question_semantic_text(
    topic="Đại số",
    prompt="Giải phương trình 2x + 6 = 14",
    options=["x = 3", "x = 4", "x = 5", "x = 10"],
    skills=["Phương trình bậc nhất", "Equation Solving Two or Fewer Steps"],
)
q_emb, provider = embedder.embed_one(q_text, prefix="passage: ")

# 3. Cập nhật trạng thái ẩn của học viên sau 1 lượt trả lời
hidden = torch.zeros((sem_dkt.num_layers, 1, sem_dkt.d_hidden), dtype=torch.float32)
prob_next, next_hidden = sem_dkt.step_single(
    q_emb=q_emb,
    response=1.0,       # 1.0 = đúng, 0.0 = sai
    elapsed_ms=4200.0,  # Thời gian phản hồi (ms)
    hidden_state=hidden,
)

# 4. Tính Standardized Semantic Probe Mastery & độ bất định
probe_mastery, uncertainty = compute_semantic_probe_mastery(
    sem_dkt, next_hidden, probe_embs=[q_emb], n_observed=1
)
print(f"Provider={provider} | Probe Mastery={probe_mastery:.3f} | Uncertainty={uncertainty:.3f}")
```

#### B. Chuẩn hóa vector 32 chiều & Xin khuyến nghị từ `DecisionSupportEngine` / `DiscreteCQL`
```python
from pathlib import Path
import torch
from classtwin.data.telemetry_state import build_state_vector
from classtwin.policies.cql import DiscreteCQL
from classtwin.policies.action_space import PEDAGOGICAL_ACTIONS, get_valid_action_mask
from classtwin.inference.state_store import ClassroomStateStore
from classtwin.inference.engine import DecisionSupportEngine

# Cách B1: Gọi trực tiếp mạng DiscreteCQL với dữ liệu thiếu kênh
partial_telemetry = {
    "meanMastery": 0.58,          # Có sẵn alias tự map về mean_mastery
    "q25Mastery": 0.39,
    "mean_attention": 0.72,
    "session_fatigue_rate": 0.41,
    "co2_ppm": 760.0,             # > 10 tự chia 1200 -> 0.633
    "timeRemainingMinutes": 45.0, # > 1 tự chia episode_duration_minutes
    "last_action": "lecture",
}
x_state, mask, feat_dict = build_state_vector(
    telemetry=partial_telemetry,
    d_state=32,
    return_mask=True,
    episode_duration_minutes=180.0,
)

sd = torch.load("output/models/semantic_gru/cql_policy.pt", map_location="cpu")
cql = DiscreteCQL(d_state=32, num_actions=len(PEDAGOGICAL_ACTIONS), d_hidden=128)
cql.q_net.load_state_dict(sd)
cql.q_net.eval()

valid_mask = get_valid_action_mask(time_remaining_minutes=45.0, current_cumulative_workload=3.0)
q_values = cql.compute_q_values(x_state, valid_mask)
best_idx, best_action = cql.select_action(x_state, valid_mask, deterministic=True)
print("Recommended action:", best_action, "| Q-values:", q_values)

# Cách B2: Dùng DecisionSupportEngine (có Safe Fallback khi coverage thấp)
store = ClassroomStateStore()
engine = DecisionSupportEngine(state_store=store, cql_policy=cql, dkt_active=True)
rec = engine.generate_recommendation(
    class_id="my_class_01",
    topic="Đại số 7",
    time_remaining_minutes=45.0,
    current_workload=3.0,
    policy_mode="cql_explicit",   # hoặc "cql_irl"
    custom_telemetry=partial_telemetry,
)
print(rec["recommended_action"], rec["evidence_level"], rec["explanation"])
```

#### C. Chạy mô phỏng Digital Twin & What-If Rollouts
```python
from classtwin.twin.classroom_env import ClassroomDigitalTwinEnv
from classtwin.twin.scenarios import counterfactual_twin_rollout

env = ClassroomDigitalTwinEnv(cohort_size=48, episode_duration_minutes=90.0, use_real_data=True, seed=42)
state_0 = env.reset()
what_if_quiz = counterfactual_twin_rollout(base_env=env, candidate_action="quiz", duration_minutes=3.0, num_mc_samples=6)
print("What-If Quiz:", what_if_quiz)
```

---

### Cách 2: Gọi qua REST API (`scripts/run_api.py`)
Khởi chạy server cục bộ hoặc LAN:
```bash
python scripts/run_api.py --host 0.0.0.0 --port 8000 --no-browser
```

Các endpoint chính:
| Nhóm | Method & Path | Mô tả & Trường dữ liệu chính |
| :--- | :--- | :--- |
| **Health / Models** | `GET /v1/policies/status` | Kiểm tra nhánh model đang nạp (`semantic_gru` / `gru_standard`), trạng thái `embedder` |
| **Cấp slot LAN** | `POST /v1/classes/{class_id}/claim-slot` | Cấp phát slot học viên atomic tránh trùng khi nhiều tester vào cùng lúc |
| **Gửi batch sự kiện** | `POST /v1/events:batch` | Gửi mảng `events` (`event_type`: `quiz_answer`, `question_open`, `step_feedback`, `video_interact`) |
| **Nộp & chấm đáp án** | `POST /v1/assignments/{id}/answers` | Nhận `class_id`, `assignment_id`, `student_id`, `question_id`, `selected_index`, telemetry client → trả `event_id` |
| **Lấy kết quả DKT** | `GET /v1/answers/{event_id}/inference` | Poll kết quả `mastery`, `probe_mastery`, `semantic_active`, `state_snapshot` (32D) |
| **Gợi ý RL** | `POST /v1/recommendations` | Nhận `class_id`, `topic`, `time_remaining_minutes`, `current_workload`, `policy_mode` (`cql_explicit`/`cql_irl`), `telemetry` |
| **Mô phỏng What-If** | `POST /v1/simulations` | Nhận `class_id`, `candidate_actions`, `duration_minutes`, `num_samples` |
| **Phản hồi giáo viên** | `POST /v1/teacher-decisions` | Ghi nhận `decision_id`, `status` (`ACCEPTED`/`MODIFIED`/`REJECTED`), `executed_action`, `actual_duration_s` |

---

## 3. Finetuning & Retraining (Huấn luyện lại trên dữ liệu mới)

### Trường hợp 1: Finetune / Train lại `SemanticGRUDKT` từ CSV/JSONL chuẩn hóa (Khuyên dùng)
Đội ngũ phát triển thu thập dữ liệu làm bài từ LMS/app rồi chuẩn hóa thành bảng tương tự [`demo_inputs/3_finetuning_dkt_interactions_full.csv`](./demo_inputs/3_finetuning_dkt_interactions_full.csv). Để truyền trực tiếp qua `--extra-math-jsonl`, chỉ cần xuất 5 trường chuẩn (`student_id`, `question_text`, `is_correct`, `elapsed_ms`, `timestamp`) ra `.jsonl`:

```python
import csv, json
from pathlib import Path

out = Path("data/my_custom_math.jsonl")
with open("docs/demo_inputs/3_finetuning_dkt_interactions_full.csv", encoding="utf-8-sig") as fin, out.open("w", encoding="utf-8") as fout:
    for r in csv.DictReader(fin):
        rec = {
            "student_id": r["student_id"],
            "question_text": f"Topic: {r['topic']} ; Skills: {r['skill_name']} ; Question: {r['question_text']}",
            "is_correct": bool(int(r["is_correct"])),
            "elapsed_ms": float(r["elapsed_ms"]),
            "timestamp": int(r["timestamp_ms"]),
        }
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
```

Sau đó chạy lệnh huấn luyện qua CLI hoặc hàm Python [`train_semantic_dkt`](../src/classtwin/state_estimation/semantic_trainer.py):
```bash
python scripts/pipeline.py \
  --stage semantic-estimator \
  --extra-math-jsonl data/my_custom_math.jsonl \
  --max-math-rows 0 \
  --estimator-epochs 12 \
  --batch-size 128
```
*(Đặt `--max-math-rows 0` để gộp **toàn bộ** ASSISTments + Bridge to Algebra + tệp `.jsonl` mới; nếu chỉ muốn giữ riêng tệp `.jsonl`, trỏ `--data-root` sang thư mục trống chỉ chứa dữ liệu mới.)*

Checkpoint đầu ra được lưu tự động vào: `output/models/semantic_gru/semantic_gru_dkt.pt`.

---

### Trường hợp 2: Train / Finetune Offline RL (`DiscreteCQL` & `MaxEnt IRL`)
1. **Cách A — Sinh rollout tự động từ Digital Twin trên `SemanticGRUDKT` mới:**
```bash
# Explicit Multi-Objective CQL
python scripts/pipeline.py --stage policy --estimator-track semantic_gru --reward-mode explicit --policy-episodes 500 --policy-steps 10000 --no-cache

# MaxEnt Inverse RL + CQL
python scripts/pipeline.py --stage policy --estimator-track semantic_gru --reward-mode irl --policy-episodes 500 --policy-steps 10000 --no-cache
```
Checkpoint đầu ra lưu vào: `output/models/semantic_gru/cql_policy.pt`, `output/models/semantic_gru/irl_cql_policy.pt`, và `output/models/semantic_gru/latent_reward_net.pt`.

2. **Cách B — Finetune trực tiếp từ log điều phối lớp học thật (`4_finetuning_rl_transitions_32d.csv`):**
```python
import csv, json, torch
from classtwin.data.telemetry_state import FEATURE_NAMES_32
from classtwin.policies.cql import DiscreteCQL
from classtwin.policies.action_space import PEDAGOGICAL_ACTIONS

rows = list(csv.DictReader(open("docs/demo_inputs/4_finetuning_rl_transitions_32d.csv", encoding="utf-8-sig")))
s = torch.tensor([[float(r[f"s_{i:02d}_{n}"]) for i, n in enumerate(FEATURE_NAMES_32)] for r in rows], dtype=torch.float32)
ns = torch.tensor([[float(r[f"next_{i:02d}_{n}"]) for i, n in enumerate(FEATURE_NAMES_32)] for r in rows], dtype=torch.float32)
a = torch.tensor([int(r["action_id"]) for r in rows], dtype=torch.long)
rew = torch.tensor([float(r["reward"]) for r in rows], dtype=torch.float32)
dur = torch.tensor([float(r["duration_s"]) for r in rows], dtype=torch.float32)
done = torch.tensor([float(r["done"]) for r in rows], dtype=torch.float32)
mask = torch.tensor([json.loads(r["next_valid_action_mask"]) for r in rows], dtype=torch.float32)

cql = DiscreteCQL(d_state=32, num_actions=len(PEDAGOGICAL_ACTIONS), d_hidden=128)
cql.q_net.load_state_dict(torch.load("output/models/semantic_gru/cql_policy.pt", map_location="cpu"))
metrics = cql.train_batch(s, a, rew, ns, dur, done, mask)
print("RL finetune step:", metrics)
```

*(Lưu ý: dùng `--no-cache` khi đổi `semantic_gru_dkt.pt` mới để sinh lại replay buffer `data/cache/rollout_transitions_*_semantic_gru_dim32.pt` thay vì đọc buffer cũ.)*

---

### Trường hợp 3: Chạy full pipeline quy mô lớn trên GPU cloud (Modal)
Khi cần train toàn bộ ~76M tương tác EdNet + 100% ASSISTments & Bridge to Algebra + 1,000 episodes RL:
```bash
modal run --detach modal_runner/run_full_pipeline.py --resume --skip-upload --rl-track semantic_gru
```
Xem chi tiết tại [`modal_runner/README.md`](../modal_runner/README.md).

---

## 4. Tóm tắt Không gian Hành động & 32 Chiều Trạng thái

### 5 Hành động Sư phạm (`PEDAGOGICAL_ACTIONS`)
- `lecture` (mặc định `15` phút)
- `quiz` (mặc định `3` phút)
- `groupwork` (mặc định `10` phút)
- `discussion` (mặc định `8` phút)
- `break` (mặc định `5` phút — dùng để hồi phục tập trung & giảm mệt mỏi / CO2)

### 9 Nhóm Đặc trưng trong Vector Trạng thái 32 Chiều (`FEATURE_NAMES_32`)
1. **Nhóm 1 (0–4) Knowledge (`ASSISTments + EdNet-KT1`):** `mean_mastery`, `q25_mastery`, `q75_mastery`, `var_mastery`, `rho_weak`
2. **Nhóm 2 (5–7) Attention & Media (`EdNet KT2–KT4`):** `mean_attention`, `video_engagement_ratio`, `session_fatigue_rate`
3. **Nhóm 3 (8–11) Affect (`ASSISTments Affect`):** `prob_frustrated`, `prob_confused`, `prob_concentrating`, `prob_bored`
4. **Nhóm 4 (12–15) Wearables (`Empatica E4`):** `eda_stress_level`, `hr_strain`, `acc_restlessness`, `skin_temp_norm`
5. **Nhóm 5 (16–18) Indoor IoT (`In-Gauge`):** `co2_norm`, `temp_norm`, `noise_norm`
6. **Nhóm 6 (19–21) Social (`SocioPatterns`):** `peer_clustering_coef`, `friendship_homophily`, `isolated_student_ratio`
7. **Nhóm 7 (22–24) LMS Macro (`OULAD`):** `lms_vle_activity_rate`, `lms_submission_regularity`, `lms_risk_at_dropout`
8. **Nhóm 8 (25–27) ITS Step (`Bridge to Algebra`):** `step_error_rate`, `hint_request_intensity`, `step_latency_norm`
9. **Nhóm 9 (28–31) Control:** `time_remaining_norm`, `teacher_workload_norm`, `last_action_norm`, `consecutive_repetition_norm`
