import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from classtwin.inference import api
from classtwin.inference.course_store import CourseStore
from classtwin.inference.state_store import ClassroomStateStore


def test_grading_returns_while_inference_waits_and_keeps_answer_order(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "repo_root", tmp_path)
    monkeypatch.setattr(api, "course_store", CourseStore(tmp_path / "course.sqlite3"))
    monkeypatch.setattr(api, "store", ClassroomStateStore())
    monkeypatch.setattr(api, "demo_envs", {})
    monkeypatch.setattr(api, "_answer_jobs", {})

    started = threading.Event()
    release = threading.Event()
    processed = []

    def slow_estimator(class_id, student_id, event, *, build_snapshot):
        started.set()
        assert release.wait(10)
        processed.append(event["event_id"])
        event["state_snapshot"] = {"event_id": event["event_id"]}
        return {
            "prev_mastery": 0.5,
            "new_mastery": 0.6,
            "probe_mastery": 0.65,
            "uncertainty": 0.3,
            "dkt_active": True,
            "semantic_active": False,
            "embed_provider": None,
        }

    monkeypatch.setattr(api, "_apply_quiz_answer_to_student", slow_estimator)
    class_id = "class_scic_01"
    assignment = api.course_store.get_active_assignment(class_id, include_answers=True)
    question = assignment["questions"][0]
    correct_index = question["correct_index"]
    wrong_index = (correct_index + 1) % len(question["options"])
    answer_url = f"/v1/assignments/{assignment['id']}/answers"
    payload = {
        "class_id": class_id,
        "assignment_id": assignment["id"],
        "student_id": "test-learner",
        "question_id": question["id"],
    }

    with TestClient(api.app) as client, ThreadPoolExecutor(max_workers=1) as requests:
        try:
            first_request = requests.submit(client.post, answer_url, json={**payload, "selected_index": correct_index})
            assert started.wait(5)
            first = first_request.result(timeout=3)
            assert first.status_code == 200
            first_answer = first.json()
            assert first_answer["is_correct"] is True
            assert first_answer["explanation"] == question["explanation"]
            assert first_answer["inference_status"] == "pending"
            first_id = first_answer["event_id"]
            assert client.get(f"/v1/answers/{first_id}/inference").json() == {"inference_status": "pending"}

            second = client.post(answer_url, json={**payload, "selected_index": wrong_index})
            assert second.status_code == 200
            second_answer = second.json()
            assert second_answer["is_correct"] is False
            second_id = second_answer["event_id"]
            assert not processed
        finally:
            release.set()
            for job in api._answer_jobs.values():
                job.result(timeout=5)

        assert processed == [first_id, second_id]
        for event_id in processed:
            analysis = client.get(f"/v1/answers/{event_id}/inference").json()
            assert analysis["inference_status"] == "completed"
            assert analysis["state_snapshot"] == {"event_id": event_id}
            assert analysis["mastery"] == 0.6
