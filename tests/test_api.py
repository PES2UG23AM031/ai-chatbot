import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient

from app.main import app


def test_health() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_faq_search() -> None:
    with TestClient(app) as client:
        response = client.get("/faq", params={"q": "hostel room allotment", "limit": 3})
        assert response.status_code == 200
        assert "items" in response.json()


def test_feedback() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/feedback",
            json={
                "session_id": "test",
                "message": "How to get hall ticket?",
                "response": "Check the exam portal.",
                "rating": 5,
            },
        )
        assert response.status_code == 200
        assert response.json()["status"] == "saved"
