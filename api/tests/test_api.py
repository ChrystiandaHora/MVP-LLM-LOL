import pytest

from app import create_app
from conftest import MODEL_INFO_PATH


@pytest.fixture
def client(predictor, history):
    return create_app(predictor, history, MODEL_INFO_PATH).test_client()


def test_health_reports_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_predict_returns_winner(client, even_match):
    response = client.post("/predict", json={**even_match, "gold_diff": 5000, "xp_diff": 4000})

    assert response.status_code == 200
    body = response.get_json()
    assert body["blue_wins"] is True
    assert body["winner"] == "Time Azul"
    assert 0.5 <= body["probability"] <= 1.0
    assert body["blue_probability"] == body["probability"]


def test_predict_explains_each_factor(client, even_match):
    body = client.post("/predict", json={**even_match, "gold_diff": 5000}).get_json()

    gold = next(c for c in body["contributions"] if c["feature"] == "gold_diff")
    assert len(body["contributions"]) == len(even_match)
    assert gold["label"] == "Ouro"
    assert gold["impact"] > 0


def test_predict_is_saved_in_history(client, even_match):
    client.post("/predict", json={**even_match, "kills_diff": 3})

    entries = client.get("/history").get_json()["entries"]

    assert len(entries) == 1
    assert entries[0]["stats"]["kills_diff"] == 3
    assert entries[0]["winner"] in {"Time Azul", "Time Vermelho"}


def test_simulate_returns_prediction_and_curve_without_saving(client, even_match):
    response = client.post("/simulate", json={"stats": even_match, "feature": "gold_diff"})

    assert response.status_code == 200
    body = response.get_json()
    assert "contributions" in body["prediction"]
    curve = body["curve"]
    assert curve["feature"] == "gold_diff"
    assert len(curve["values"]) == len(curve["blue_probability"]) > 10
    assert client.get("/history").get_json()["entries"] == []


def test_simulate_rejects_unknown_feature(client, even_match):
    response = client.post("/simulate", json={"stats": even_match, "feature": "mana_diff"})

    assert response.status_code == 422


def test_history_can_be_cleared(client, even_match):
    client.post("/predict", json=even_match)

    assert client.delete("/history").status_code == 204
    assert client.get("/history").get_json()["entries"] == []


def test_model_info_describes_the_model(client):
    response = client.get("/model")

    assert response.status_code == 200
    body = response.get_json()
    assert body["algorithm"]
    assert 0.7 <= body["test_metrics"]["accuracy"] <= 1.0
    assert {row["algorithm"] for row in body["comparison"]} >= {"KNN", "Árvore", "Naive Bayes", "SVM"}


def test_predict_accepts_first_blood_by_nobody(client, even_match):
    response = client.post("/predict", json={**even_match, "first_blood": 0.5})

    assert response.status_code == 200
    body = response.get_json()
    first_blood = next(c for c in body["contributions"] if c["feature"] == "first_blood")
    assert first_blood["impact"] == 0
    assert body["blue_probability"] == pytest.approx(0.5, abs=0.01)


def test_first_blood_by_nobody_is_saved_in_history(client, even_match):
    client.post("/predict", json={**even_match, "first_blood": 0.5})

    entries = client.get("/history").get_json()["entries"]

    assert entries[0]["stats"]["first_blood"] == 0.5


@pytest.mark.parametrize(
    "field, value",
    [
        ("gold_diff", 999_999),
        ("first_blood", 2),
        ("first_blood", 0.3),
        ("first_blood", -1),
        ("dragons_diff", -5),
        ("kills_diff", "muitos"),
    ],
)
def test_out_of_range_input_is_rejected(client, even_match, field, value):
    response = client.post("/predict", json={**even_match, field: value})

    assert response.status_code == 422


def test_missing_field_is_rejected(client, even_match):
    del even_match["xp_diff"]

    assert client.post("/predict", json=even_match).status_code == 422


def test_extra_field_is_rejected(client, even_match):
    response = client.post("/predict", json={**even_match, "summoner_name": "alguem"})

    assert response.status_code == 422
