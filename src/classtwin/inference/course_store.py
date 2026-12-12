"""Small SQLite-backed question bank and assignment store for the LMS demo."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional
from uuid import uuid4


class CourseStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS questions (
                    id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    correct_index INTEGER NOT NULL,
                    explanation TEXT NOT NULL,
                    hints_json TEXT NOT NULL DEFAULT '[]',
                    skills_json TEXT NOT NULL DEFAULT '[]',
                    embedding_json TEXT,
                    image_url TEXT,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assignments (
                    id TEXT PRIMARY KEY,
                    class_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assignment_questions (
                    assignment_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    PRIMARY KEY (assignment_id, question_id),
                    FOREIGN KEY (assignment_id) REFERENCES assignments(id),
                    FOREIGN KEY (question_id) REFERENCES questions(id)
                );
                CREATE INDEX IF NOT EXISTS idx_active_assignment
                    ON assignments(class_id, status, created_at);
            """)
            cols = {row["name"] for row in db.execute("PRAGMA table_info(questions)")}
            if "hints_json" not in cols:
                db.execute("ALTER TABLE questions ADD COLUMN hints_json TEXT NOT NULL DEFAULT '[]'")
            if "skills_json" not in cols:
                db.execute("ALTER TABLE questions ADD COLUMN skills_json TEXT NOT NULL DEFAULT '[]'")
            if "embedding_json" not in cols:
                db.execute("ALTER TABLE questions ADD COLUMN embedding_json TEXT")
            if "image_url" not in cols:
                db.execute("ALTER TABLE questions ADD COLUMN image_url TEXT")
            has_questions = db.execute("SELECT 1 FROM questions LIMIT 1").fetchone()
            if not has_questions:
                self._seed_demo(db)
            self._sync_seed_bank(db)

    @staticmethod
    def _seed_demo(db):
        now = datetime.now(timezone.utc).isoformat()
        examples = [
            (
                "demo-algebra-01",
                "Đại số",
                "Nghiệm của phương trình 2x + 6 = 14 là gì?",
                ["x = 3", "x = 4", "x = 5", "x = 10"],
                1,
                "Trừ 6 hai vế được 2x = 8, vậy x = 4.",
                [
                    "Bước 1: Chuyển hằng số +6 sang vế phải (14 − 6) để cô lập 2x.",
                    "Bước 2: Chia cả hai vế của 2x = 8 cho 2 để tìm x."
                ],
                ["Phương trình bậc nhất", "Equation Solving Two or More Steps"],
            ),
            (
                "demo-algebra-02",
                "Đại số",
                "Rút gọn 3(a + 2) − a.",
                ["2a + 6", "3a + 2", "2a + 2", "a + 6"],
                0,
                "Phân phối 3 rồi thu gọn: 3a + 6 − a = 2a + 6.",
                [
                    "Bước 1: Nhân phân phối 3 vào (a + 2) để được 3a + 6.",
                    "Bước 2: Gom các hạng tử đồng dạng: (3a − a) + 6."
                ],
                ["Thu gọn biểu thức đại số", "Distributive Property", "Combining Like Terms"],
            ),
            (
                "demo-algebra-03",
                "Đại số",
                "20% của 150 bằng bao nhiêu?",
                ["20", "25", "30", "35"],
                2,
                "20% = 0,2; 0,2 × 150 = 30.",
                [
                    "Bước 1: Đổi 20% sang dạng thập phân (20 / 100 = 0,2) hoặc 1/5.",
                    "Bước 2: Nhân 0,2 với 150 (hoặc chia 150 cho 5)."
                ],
                ["Tỷ lệ phần trăm", "Percent Of", "Calculations with Percents"],
            ),
        ]
        for question_id, topic, prompt, options, correct_index, explanation, hints, skills in examples:
            db.execute(
                "INSERT INTO questions (id, topic, prompt, options_json, correct_index, explanation, hints_json, skills_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    question_id,
                    topic,
                    prompt,
                    json.dumps(options, ensure_ascii=False),
                    correct_index,
                    explanation,
                    json.dumps(hints, ensure_ascii=False),
                    json.dumps(skills, ensure_ascii=False),
                    now,
                ),
            )
        assignment_id = "assignment-algebra-demo"
        db.execute(
            "INSERT INTO assignments VALUES (?, ?, ?, ?, ?)",
            (assignment_id, "class_scic_01", "Bài demo Đại số", "active", now),
        )
        db.executemany(
            "INSERT INTO assignment_questions VALUES (?, ?, ?)",
            [(assignment_id, row[0], index) for index, row in enumerate(examples)],
        )

    @staticmethod
    def _sync_seed_bank(db):
        seed_path = Path(__file__).resolve().parent.parent.parent.parent / "data" / "demo_class" / "question_bank_seed.json"
        if not seed_path.exists():
            return
        try:
            items = json.loads(seed_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(items, list):
            return
        now = datetime.now(timezone.utc).isoformat()
        for idx, item in enumerate(items):
            qid = str(item.get("id") or f"seed-{idx:04d}")
            db.execute(
                "INSERT OR IGNORE INTO questions (id, topic, prompt, options_json, correct_index, explanation, hints_json, skills_json, image_url, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    qid,
                    str(item.get("topic") or "Đại số"),
                    str(item.get("prompt") or ""),
                    json.dumps(item.get("options") or [], ensure_ascii=False),
                    int(item.get("correct_index", 0)),
                    str(item.get("explanation") or ""),
                    json.dumps(item.get("hints") or [], ensure_ascii=False),
                    json.dumps(item.get("skills") or [], ensure_ascii=False),
                    item.get("image_url"),
                    f"{now}-{idx:04d}",
                ),
            )
            if item.get("image_url"):
                db.execute(
                    "UPDATE questions SET image_url = ? WHERE id = ? AND (image_url IS NULL OR image_url = '')",
                    (item.get("image_url"), qid),
                )

    @staticmethod
    def _question(row: sqlite3.Row, include_embedding: bool = False) -> dict[str, Any]:
        keys = row.keys()
        raw_hints = row["hints_json"] if "hints_json" in keys else "[]"
        hints = json.loads(raw_hints or "[]")
        if not hints:
            hints = [
                f"Bước 1: Xác định dữ kiện chính và quy tắc trong chủ đề {row['topic']}.",
                "Bước 2: Kiểm tra lại phép biến đổi hoặc loại trừ đáp án không hợp lý trước khi nộp.",
            ]
        raw_skills = row["skills_json"] if "skills_json" in keys else "[]"
        skills = json.loads(raw_skills or "[]")
        raw_emb = row["embedding_json"] if "embedding_json" in keys else None
        image_url = row["image_url"] if "image_url" in keys else None
        payload: dict[str, Any] = {
            "id": row["id"],
            "topic": row["topic"],
            "prompt": row["prompt"],
            "options": json.loads(row["options_json"]),
            "correct_index": row["correct_index"],
            "explanation": row["explanation"],
            "hints": hints,
            "skills": skills,
            "image_url": image_url,
            "has_embedding": bool(raw_emb),
            "created_at": row["created_at"],
        }
        if include_embedding and raw_emb:
            payload["embedding"] = json.loads(raw_emb)
        return payload

    def list_questions(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [self._question(row) for row in db.execute("SELECT * FROM questions ORDER BY created_at, id")]

    def get_question(self, question_id: str, include_embedding: bool = False) -> Optional[dict[str, Any]]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
            return self._question(row, include_embedding=include_embedding) if row else None

    def update_question_embedding(self, question_id: str, embedding: List[float]) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE questions SET embedding_json = ? WHERE id = ?",
                (json.dumps([round(float(x), 6) for x in embedding]), question_id),
            )

    def create_question(self, payload: dict[str, Any]) -> dict[str, Any]:
        question_id = f"question-{uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        hints = [h.strip() for h in (payload.get("hints") or []) if str(h).strip()]
        skills = [s.strip() for s in (payload.get("skills") or []) if str(s).strip()]
        emb_raw = payload.get("embedding")
        emb_json = json.dumps([round(float(x), 6) for x in emb_raw]) if emb_raw else None
        with self._connect() as db:
            db.execute(
                "INSERT INTO questions (id, topic, prompt, options_json, correct_index, explanation, hints_json, skills_json, embedding_json, image_url, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    question_id,
                    payload["topic"],
                    payload["prompt"],
                    json.dumps(payload["options"], ensure_ascii=False),
                    payload["correct_index"],
                    payload["explanation"],
                    json.dumps(hints, ensure_ascii=False),
                    json.dumps(skills, ensure_ascii=False),
                    emb_json,
                    payload.get("image_url"),
                    now,
                ),
            )
            row = db.execute("SELECT * FROM questions WHERE id = ?", (question_id,)).fetchone()
            return self._question(row)

    def publish_assignment(self, class_id: str, title: str, question_ids: list[str]) -> dict[str, Any]:
        assignment_id = f"assignment-{uuid4().hex[:12]}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            found = {row[0] for row in db.execute(
                f"SELECT id FROM questions WHERE id IN ({','.join('?' for _ in question_ids)})", question_ids
            )}
            if len(found) != len(set(question_ids)):
                raise ValueError("Một hoặc nhiều câu hỏi không tồn tại.")
            db.execute("UPDATE assignments SET status = 'archived' WHERE class_id = ? AND status = 'active'", (class_id,))
            db.execute("INSERT INTO assignments VALUES (?, ?, ?, 'active', ?)", (assignment_id, class_id, title, now))
            db.executemany(
                "INSERT INTO assignment_questions VALUES (?, ?, ?)",
                [(assignment_id, question_id, position) for position, question_id in enumerate(question_ids)],
            )
        return self.get_active_assignment(class_id, include_answers=True)

    def get_active_assignment(
        self,
        class_id: str,
        include_answers: bool = False,
        include_embeddings: bool = False,
    ) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM assignments WHERE class_id = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
                (class_id,),
            ).fetchone()
            if row is None:
                return None
            questions = db.execute(
                "SELECT q.* FROM questions q JOIN assignment_questions aq ON q.id = aq.question_id "
                "WHERE aq.assignment_id = ? ORDER BY aq.position",
                (row["id"],),
            ).fetchall()
            payload = {
                "id": row["id"], "class_id": row["class_id"], "title": row["title"],
                "status": row["status"], "created_at": row["created_at"],
                "questions": [self._question(question, include_embedding=include_embeddings) for question in questions],
            }
            if not include_answers:
                for question in payload["questions"]:
                    question.pop("correct_index", None)
                    question.pop("explanation", None)
            return payload

    def get_assignment_answer(
        self,
        class_id: str,
        assignment_id: str,
        question_id: str,
        include_embedding: bool = False,
    ) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT q.* FROM questions q "
                "JOIN assignment_questions aq ON q.id = aq.question_id "
                "JOIN assignments a ON aq.assignment_id = a.id "
                "WHERE a.id = ? AND a.class_id = ? AND q.id = ?",
                (assignment_id, class_id, question_id),
            ).fetchone()
            return self._question(row, include_embedding=include_embedding) if row else None
