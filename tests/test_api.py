import pytest
from fastapi.testclient import TestClient

from api.main import app
from lod.schema import EXAMPLE

client = TestClient(app)


def test_health_reports_loaded_model():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"].startswith("v")


def test_predict_valid_applicant():
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability_good"] <= 1.0
    assert body["decision"] in {"approve", "refer_to_human_review"}
    assert body["segment_name"]


def test_predict_is_deterministic():
    a = client.post("/predict", json=EXAMPLE).json()
    b = client.post("/predict", json=EXAMPLE).json()
    assert a == b


@pytest.mark.parametrize("field,value", [("purpose", "spaceship"), ("amount", -5), ("age", 12),
                                         ("installment_rate", 9)])
def test_predict_rejects_invalid_values(field, value):
    r = client.post("/predict", json={**EXAMPLE, field: value})
    assert r.status_code == 422


def test_predict_rejects_protected_attribute():
    """The service must not accept sex/marital status, even if a client sends it."""
    r = client.post("/predict", json={**EXAMPLE, "personal_status_sex": "female : divorced/separated/married"})
    assert r.status_code == 422


def test_predict_rejects_missing_field():
    body = dict(EXAMPLE)
    body.pop("duration")
    assert client.post("/predict", json=body).status_code == 422


def test_riskier_profile_scores_lower():
    safe = client.post("/predict", json=EXAMPLE).json()["probability_good"]
    risky = client.post("/predict", json={**EXAMPLE, "status": "... < 0 DM", "duration": 60,
                                          "amount": 15000, "credit_history": "delay in paying off in the past",
                                          "savings": "... < 100 DM"}).json()["probability_good"]
    assert risky < safe
