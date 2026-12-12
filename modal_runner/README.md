# Hướng dẫn chạy & deploy trên Modal (`modal_runner/`)

## Phân biệt nhanh 3 script trong `modal_runner/`

1. **`modal deploy modal_runner/embed_service.py`**
   - **CHỈ tạo microservice `/embed` serverless** trên Modal (giữ `intfloat/multilingual-e5-small` để chuyển câu hỏi/kỹ năng Toán từ LMS thành vector 384 chiều).
   - **KHÔNG chạy training** bất kỳ mô hình nào.
   - Chạy xong sẽ in ra URL endpoint (ví dụ `https://<workspace>--classtwin-embed.modal.run`) để bạn gán vào biến môi trường `CLASSTWIN_EMBED_URL` trên Render hoặc `.env`.

2. **`modal run modal_runner/run_full_pipeline.py`** *(Khuyên dùng để train quy mô lớn)*
   - Chạy **toàn bộ Training + Evaluation quy mô lớn** trên **GPU A10G + 64 GB RAM** (chống OOM cho toàn bộ dữ liệu):
     - **GRU-DKT (`gru_dkt.pt`)** trên toàn bộ **1,521 EdNet train shards (~76,050,000 tương tác) + 194 val shards**, kiến trúc 2 lớp + CosineAnnealingLR + Validation `ECE/Brier`.
     - **Semantic-GRU-DKT (`semantic_gru_dkt.pt`)** trên **100% ASSISTments + 100% Bridge to Algebra** (mặc định `max_math_rows=0` nghĩa là lấy hết toàn bộ, tùy chọn `--with-foundational-assist`), kiến trúc 2 lớp tương tác phân cực + chuẩn hóa độ khó đề bài.
     - **Offline RL (`cql_policy.pt` & `irl_cql_policy.pt` + `latent_reward_net.pt`)** trên Digital Twin 32 chiều đa nguồn (`1,000` episodes, `25,000` gradient steps cho cả Explicit CQL và MaxEnt IRL).
     - **Benchmark Evaluation (`evaluation_report.json` + `release_manifest.json`)**: Đánh giá `GRUDKT`, `SemanticGRUDKT`, `Uniform Random`, `Expert Heuristic`, `CQL (Explicit)`, `IRL-CQL (Latent)`, Shannon Entropy và độ nhạy mastery.
   - In đầy đủ thanh tiến trình **`tqdm` + logs** theo từng epoch/step và **tự động tải toàn bộ checkpoints + báo cáo về thư mục `output/` trên máy của bạn** sau khi chạy xong.

3. **`modal run modal_runner/train_semantic_dkt.py`**
   - Chỉ chạy nhanh riêng bước train **Semantic-GRU-DKT** (trên GPU T4 + 32 GB RAM) và tự tải `output/models/semantic_gru_dkt.pt` về máy.

---

## Bước 1: Cài đặt & đăng nhập Modal

```bash
pip install modal
modal setup
```

---

## Bước 2: Tạo API `/embed` cho LMS (chỉ tạo endpoint, không train)

```bash
modal deploy modal_runner/embed_service.py
```
Sao chép URL `https://<workspace>--classtwin-embed.modal.run` in ra và đặt vào:
- `.env` (khi chạy local): `CLASSTWIN_EMBED_URL=https://<workspace>--classtwin-embed.modal.run`
- **Render Dashboard → Environment**: `CLASSTWIN_EMBED_URL=...`

---

## Bước 3: Chạy 1 lệnh duy nhất (tự động upload data + train + đánh giá + tải checkpoint)

Cả `run_full_pipeline.py` lẫn `train_semantic_dkt.py` đều **tự kiểm tra Volume trên Modal**: mục nào chưa có trên cloud sẽ **tự động upload từ `data/` cục bộ lên trước khi training**, mục nào đã có sẵn sẽ tự động bỏ qua (và tự bỏ qua các file `.zip` trùng lặp hoặc ~11.4 GB wearable dư thừa không dùng tới, chỉ đẩy ~3.5 GB dữ liệu cần thiết).

Bạn chỉ cần cắm terminal chạy 1 lệnh qua đêm:
```bash
modal run modal_runner/run_full_pipeline.py
```

*(Khuyên dùng nếu máy tính/laptop dễ ngủ hoặc Wi-Fi không ổn định: thêm `--detach` để job tiếp tục chạy hoàn toàn trên cloud Modal ngay cả khi terminal ngắt kết nối, rồi sáng hôm sau tải checkpoint bằng `modal volume get classtwin-outputs ...`:)*
```bash
modal run --detach modal_runner/run_full_pipeline.py
```

*(Nếu về sau muốn ép upload lại hoặc đẩy toàn bộ ~18 GB dữ liệu thô kể cả 2.87 GB CSV affect / 11.4 GB wearables, dùng thêm `--force-upload --upload-full-raw`; nếu chỉ muốn chạy lại bước train mà bỏ qua bước kiểm tra upload, dùng `--skip-upload`.)*

Một số cờ tùy chỉnh hữu ích khác:
```bash
# Chỉnh số epoch / episodes / steps theo ý muốn
modal run modal_runner/run_full_pipeline.py \
  --dkt-epochs 12 \
  --semantic-epochs 15 \
  --policy-episodes 1000 \
  --policy-steps 30000 \
  --eval-episodes 30

# Chạy tiếp phần còn dang dở (tự di dời trọng số cũ vào gru_standard/ & semantic_gru/, giữ nguyên gru_dkt.pt & semantic_gru_dkt.pt và chỉ train nốt RL cho semantic_gru)
modal run --detach modal_runner/run_full_pipeline.py --resume --skip-upload --rl-track semantic_gru

# Chạy bỏ qua bước GRU-DKT cũ nếu bạn chỉ muốn train lại Semantic + RL + Eval
modal run modal_runner/run_full_pipeline.py --skip-dkt
```

### Tải lại checkpoint thủ công (nếu bị rớt mạng giữa chừng)
Tất cả checkpoint được `commit` ngay sau mỗi giai đoạn lên Volume `classtwin-outputs`. Nếu terminal local bị ngắt giữa chừng, các model đã xong vẫn còn nguyên trên cloud và có thể tải về bất cứ lúc nào:
```bash
modal volume ls classtwin-outputs
modal volume get classtwin-outputs models/ output/models/
modal volume get classtwin-outputs artifacts/ output/artifacts/
modal volume get classtwin-outputs release_manifest.json output/release_manifest.json
```

Sau khi các file `.pt` đã nằm trong `output/models/`, bạn chỉ cần `git add output/models/ output/artifacts/ && git commit && git push origin main` để Render cập nhật trọng số mới nhất.
