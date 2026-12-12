"""Creates and uploads the Hugging Face Embedding Space via huggingface_hub CLI/API.

Prerequisites:
    hf auth login   (or export HF_TOKEN=hf_xxx)

Usage:
    python scripts/deploy_hf_space.py --space-name classtwin-math-embed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError


def main() -> int:
    parser = argparse.ArgumentParser(description="Create and deploy ClassTwin HF Embedding Space")
    parser.add_argument("--space-name", type=str, default="classtwin-math-embed", help="Hugging Face Space name")
    parser.add_argument("--owner", type=str, default=None, help="HF username/org (defaults to logged-in user)")
    parser.add_argument("--model-id", type=str, default="intfloat/multilingual-e5-small", help="SentenceTransformer model id")
    parser.add_argument("--private", action="store_true", help="Create as private Space")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except LocalTokenNotFoundError:
        print(
            "[ERROR] Chưa đăng nhập Hugging Face.\n"
            "Hãy chạy 1 trong 2 cách sau trước khi deploy Space:\n"
            "  1) hf auth login\n"
            "  2) set HF_TOKEN=hf_xxx (PowerShell: $env:HF_TOKEN='hf_xxx')"
        )
        return 1

    owner = args.owner or who.get("name")
    repo_id = f"{owner}/{args.space_name}"
    space_dir = Path(__file__).resolve().parent.parent / "hf_embed_space"
    if not space_dir.exists():
        print(f"[ERROR] Không tìm thấy thư mục {space_dir}")
        return 1

    print(f"[HF CLI] Đang tạo/kiểm tra Space '{repo_id}' (Docker SDK)...")
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
    except HfHubHTTPError as err:
        if err.response is not None and err.response.status_code == 402:
            print(
                "\n[INFO] Hugging Face yêu cầu gói HF PRO để tạo Docker/Gradio Space.\n"
                "Bạn KHÔNG cần nâng cấp HF PRO — hãy dùng 1 trong 2 cách miễn phí sau:\n"
                "  Cách 1 (Khuyên dùng - Free $30/tháng trên Modal):\n"
                "    modal deploy modal_runner/embed_service.py\n"
                "    -> Đặt URL endpoint nhận được vào CLASSTWIN_EMBED_URL\n"
                "  Cách 2 (Dùng trực tiếp HF Inference Router với HF_TOKEN miễn phí):\n"
                "    Đặt HF_TOKEN=hf_xxx trong .env hoặc Render Environment\n"
                "    (hệ thống tự gọi https://router.huggingface.co/hf-inference/models/intfloat/multilingual-e5-small/pipeline/feature-extraction)\n"
            )
            return 1
        raise
    if args.model_id:
        api.add_space_variable(repo_id=repo_id, key="EMBED_MODEL_ID", value=args.model_id)

    print(f"[HF CLI] Đang tải thư mục {space_dir} lên {repo_id}...")
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy ClassTwin Math Semantic Embedder Space",
    )

    embed_url = f"https://{owner.lower()}-{args.space_name.lower()}.hf.space/embed"
    print("\n[DONE] Đã đẩy mã nguồn HF Space thành công!")
    print(f"  - Space URL: https://huggingface.co/spaces/{repo_id}")
    print(f"  - API Embed: {embed_url}")
    print("\nBước tiếp theo trên Render / Local:")
    print(f"  Đặt biến môi trường: CLASSTWIN_EMBED_URL={embed_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
