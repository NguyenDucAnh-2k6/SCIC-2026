"""Generate a deterministic, synthetic whole-class LMS dataset bundle."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from classtwin.data.telemetry_state import build_state_snapshot  # noqa: E402


CLASS_ID = "class_scic_01"
ASSIGNMENT_ID = "assignment-algebra-demo"
QUESTION_IDS = ("demo-algebra-01", "demo-algebra-02", "demo-algebra-03")
CORRECT_INDICES = (1, 0, 2)
CORRECT_RATES = (71, 64, 76)
STUDENT_COUNT = 48
OUTPUT_DIR = REPO_ROOT / "data" / "demo_class" / CLASS_ID
BASE_TS_MS = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp() * 1000)


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    roster = [
        {
            "id": f"demo_learner_{index + 1:03d}",
            "display_name": f"Học viên {index + 1:02d}",
            "class_id": CLASS_ID,
            "is_synthetic": True,
        }
        for index in range(STUDENT_COUNT)
    ]
    write_json(OUTPUT_DIR / "roster.json", roster)

    mastery_by_student = {row["id"]: 0.5 for row in roster}
    events = []
    for question_index, (question_id, correct_index, correct_rate) in enumerate(
        zip(QUESTION_IDS, CORRECT_INDICES, CORRECT_RATES)
    ):
        for student_index, student in enumerate(roster):
            score = (student_index * 17 + question_index * 29) % 100
            is_correct = score < correct_rate
            hints_used = (student_index + question_index * 2) % 4
            first_click_ms = 700 + ((student_index * 263 + question_index * 619) % 13000)
            response_ms = first_click_ms + 6000 + ((student_index * 1773 + question_index * 2311) % 42000)
            video_progress = round(0.28 + ((student_index * 19 + question_index * 23) % 73) / 100.0, 3)
            cursor_jitter = round(0.04 + ((student_index * 31 + question_index * 17) % 80) / 100.0, 3)
            dwell_ms = first_click_ms + 150 + ((student_index * 97 + question_index * 211) % 5000)
            click_count = 1 + ((student_index + question_index * 2) % 4)
            focus_ratio = float(np.clip(
                0.42 + 0.42 * video_progress - 0.06 * hints_used + (0.05 if is_correct else -0.06),
                0.15,
                0.98,
            ))
            fatigue = float(np.clip(0.12 + question_index * 0.10 + response_ms / 180000.0, 0.0, 1.0))
            confidence = max(0.35, 1.0 - min(hints_used, 3) * 0.15)
            mastery = mastery_by_student[student["id"]]
            mastery_by_student[student["id"]] = float(
                np.clip(mastery + (0.05 * confidence if is_correct else -0.05), 0.0, 1.0)
            )

            observed_masteries = list(mastery_by_student.values())[: student_index + 1]
            # For later question rounds all learners have already been observed.
            if question_index > 0:
                observed_masteries = list(mastery_by_student.values())
            event = {
                "event_id": f"demo_{student['id']}_q{question_index + 1}",
                "event_type": "quiz_answer",
                "class_id": CLASS_ID,
                "assignment_id": ASSIGNMENT_ID,
                "student_id": student["id"],
                "question_id": question_id,
                "selected_index": correct_index if is_correct else (correct_index + 1) % 4,
                "is_correct": is_correct,
                "first_click_ms": first_click_ms,
                "response_ms": response_ms,
                "hints_used": hints_used,
                "video_progress": video_progress,
                "focus_ratio": focus_ratio,
                "cursor_jitter": cursor_jitter,
                "dwell_ms": dwell_ms,
                "click_count": click_count,
                "session_fatigue_estimate": fatigue,
                "event_ts_ms": BASE_TS_MS + question_index * 86_400_000 + student_index * 30_000,
                "source": "synthetic_demo_dataset",
                "is_synthetic": True,
            }

            affect_scores = {
                "prob_frustrated": 0.10 + (0.42 if not is_correct else 0.0) + 0.12 * hints_used + 0.12 * cursor_jitter,
                "prob_confused": 0.12 + (0.35 if not is_correct else 0.0) + min(0.25, dwell_ms / 60000.0),
                "prob_concentrating": 0.20 + 0.50 * focus_ratio + (0.10 if is_correct else 0.0),
                "prob_bored": 0.08 + 0.30 * (1.0 - video_progress) + 0.08 * (click_count == 1),
            }
            affect_total = sum(affect_scores.values())
            affect_scores = {name: value / affect_total for name, value in affect_scores.items()}

            event["state_snapshot"] = build_state_snapshot(
                telemetry={"video_engagement_ratio": video_progress},
                derived_features={
                    "mean_mastery": float(np.mean(observed_masteries)),
                    "q25_mastery": float(np.percentile(observed_masteries, 25)),
                    "q75_mastery": float(np.percentile(observed_masteries, 75)),
                    "var_mastery": float(np.var(observed_masteries)),
                    "rho_weak": float(np.mean(np.asarray(observed_masteries) < 0.4)),
                    "mean_attention": focus_ratio,
                    "session_fatigue_rate": fatigue,
                    **affect_scores,
                    "step_error_rate": 0.0 if is_correct else 1.0,
                    "hint_request_intensity": hints_used / 3.0,
                    "step_latency_norm": min(1.0, first_click_ms / 60000.0),
                },
                source_details={
                    "mean_mastery": "synthetic: current mastery estimates of learners who have answered",
                    "q25_mastery": "synthetic: 25th percentile of observed class mastery estimates",
                    "q75_mastery": "synthetic: 75th percentile of observed class mastery estimates",
                    "var_mastery": "synthetic: variance of observed class mastery estimates",
                    "rho_weak": "synthetic: share of class mastery estimates below 0.40",
                    "mean_attention": "synthetic: focus proxy derived from focus_ratio, video_progress, hints, and answer outcome",
                    "session_fatigue_rate": "synthetic: session-position and response-time proxy; not a physiological measure",
                    "prob_frustrated": "synthetic: heuristic from answer outcome, hint use, and cursor_jitter; not a diagnosis",
                    "prob_confused": "synthetic: heuristic from answer outcome and dwell_ms; not a diagnosis",
                    "prob_concentrating": "synthetic: heuristic from focus_ratio and answer outcome; not a diagnosis",
                    "prob_bored": "synthetic: heuristic from video_progress and click_count; not a diagnosis",
                    "step_error_rate": "synthetic: one-question error proxy; not a fine-grained solver trace",
                    "hint_request_intensity": "synthetic: hints_used / 3, clipped to [0, 1]",
                    "step_latency_norm": "synthetic: first_click_ms / 60000, clipped to [0, 1]",
                },
            )
            events.append(event)

    events_path = OUTPUT_DIR / "events.jsonl"
    events_path.write_text(
        "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
        encoding="utf-8",
    )
    roster_path = OUTPUT_DIR / "roster.json"
    manifest = {
        "format_version": "classtwin-demo-class-v1",
        "class_id": CLASS_ID,
        "class_name": "Lớp demo SCIC",
        "is_synthetic": True,
        "description": "Dữ liệu tạo xác định để trình diễn; không đại diện cho học viên thật.",
        "roster_file": "roster.json",
        "roster_sha256": sha256(roster_path),
        "events_file": "events.jsonl",
        "events_sha256": sha256(events_path),
        "assignment_id": ASSIGNMENT_ID,
        "question_ids": list(QUESTION_IDS),
        "student_count": STUDENT_COUNT,
        "event_count": len(events),
        "event_rounds": len(QUESTION_IDS),
        "state_schema_version": events[-1]["state_snapshot"]["schema_version"],
        "telemetry_fields": [
            "first_click_ms", "response_ms", "hints_used", "video_progress",
            "focus_ratio", "cursor_jitter", "dwell_ms", "click_count",
        ],
        "synthetic_feature_dimensions": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 25, 26, 27],
        "generated_at": "2026-11-28",
    }
    write_json(OUTPUT_DIR / "manifest.json", manifest)
    print(f"Generated {STUDENT_COUNT} synthetic learners and {len(events)} answer events at {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
