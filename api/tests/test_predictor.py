import shutil
from pathlib import Path

import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from predictor import ModelIntegrityError, Prediction, Predictor


def test_predict_returns_winner_and_probability(predictor: Predictor, even_match: dict):
    result = predictor.predict(even_match)

    assert isinstance(result, Prediction)
    assert isinstance(result.blue_wins, bool)
    assert 0.5 <= result.probability <= 1.0


def test_large_gold_and_xp_lead_favours_blue(predictor: Predictor, even_match: dict):
    blue_ahead = {**even_match, "gold_diff": 6000, "xp_diff": 5000, "kills_diff": 8}

    assert predictor.predict(blue_ahead).blue_wins is True


def test_large_gold_and_xp_deficit_favours_red(predictor: Predictor, even_match: dict):
    red_ahead = {**even_match, "gold_diff": -6000, "xp_diff": -5000, "kills_diff": -8}

    assert predictor.predict(red_ahead).blue_wins is False


def test_blue_probability_is_consistent_with_winner(predictor: Predictor, even_match: dict):
    result = predictor.predict({**even_match, "gold_diff": -3000})

    assert result.blue_probability == pytest.approx(1 - result.probability)


def test_contributions_cover_every_feature(predictor: Predictor, even_match: dict):
    result = predictor.predict(even_match)

    assert [c.feature for c in result.contributions] == list(predictor.features)


def test_gold_lead_pushes_towards_blue(predictor: Predictor, even_match: dict):
    result = predictor.predict({**even_match, "gold_diff": 4000})

    impact = {c.feature: c.impact for c in result.contributions}
    assert impact["gold_diff"] > 0.05
    assert impact["dragons_diff"] == pytest.approx(0, abs=1e-9)


def test_gold_deficit_pushes_towards_red(predictor: Predictor, even_match: dict):
    result = predictor.predict({**even_match, "gold_diff": -4000})

    impact = {c.feature: c.impact for c in result.contributions}
    assert impact["gold_diff"] < -0.05


def test_curve_returns_blue_probability_per_value(predictor: Predictor, even_match: dict):
    values = [-6000, -3000, 0, 3000, 6000]

    curve = predictor.curve(even_match, "gold_diff", values)

    assert len(curve) == len(values)
    assert all(0 <= p <= 1 for p in curve)
    assert curve[0] < 0.5 < curve[-1]


def test_curve_rejects_unknown_feature(predictor: Predictor, even_match: dict):
    with pytest.raises(ValueError, match="mana_diff"):
        predictor.curve(even_match, "mana_diff", [0, 1])


def test_missing_feature_is_rejected(predictor: Predictor, even_match: dict):
    incomplete = {k: v for k, v in even_match.items() if k != "gold_diff"}

    with pytest.raises(ValueError, match="gold_diff"):
        predictor.predict(incomplete)


def test_unknown_feature_is_rejected(predictor: Predictor, even_match: dict):
    with pytest.raises(ValueError, match="summoner_name"):
        predictor.predict({**even_match, "summoner_name": 1})


def test_pipeline_without_scaler_is_supported(even_match: dict):
    """Árvore e Naive Bayes podem vencer o grid search com o passo 'passthrough'."""
    frame = pd.DataFrame([even_match, {**even_match, "gold_diff": 5000}])
    pipeline = Pipeline([("scaler", "passthrough"), ("model", GaussianNB())]).fit(frame, [0, 1])

    result = Predictor(pipeline).predict(even_match)

    assert isinstance(result.blue_wins, bool)


def test_tampered_model_is_refused(model_path: Path, tmp_path: Path):
    copy = tmp_path / "model.pkl"
    shutil.copy(model_path, copy)
    (tmp_path / "model.pkl.sha256").write_text("0" * 64)

    with pytest.raises(ModelIntegrityError):
        Predictor.load(copy)


def test_model_without_checksum_is_refused(model_path: Path, tmp_path: Path):
    copy = tmp_path / "model.pkl"
    shutil.copy(model_path, copy)

    with pytest.raises(ModelIntegrityError):
        Predictor.load(copy)
