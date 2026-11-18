from pathlib import Path

from history import PredictionHistory
from predictor import Prediction

STATS = {
    "gold_diff": 1500,
    "xp_diff": 900,
    "kills_diff": 2,
    "dragons_diff": 1,
    "heralds_diff": 0,
    "towers_diff": 0,
    "first_blood": 1,
}
BLUE_WIN = Prediction(blue_wins=True, probability=0.71, blue_probability=0.71, contributions=())
RED_WIN = Prediction(blue_wins=False, probability=0.64, blue_probability=0.36, contributions=())


def test_recorded_prediction_is_listed(history: PredictionHistory):
    saved = history.record(STATS, BLUE_WIN)

    entries = history.latest()

    assert entries == [saved]
    assert entries[0].stats == STATS
    assert entries[0].blue_wins is True
    assert entries[0].probability == 0.71


def test_latest_lists_newest_first_and_respects_limit(history: PredictionHistory):
    for gold in (100, 200, 300):
        history.record({**STATS, "gold_diff": gold}, BLUE_WIN)

    entries = history.latest(limit=2)

    assert [e.stats["gold_diff"] for e in entries] == [300, 200]


def test_history_survives_a_new_instance(tmp_path: Path):
    url = f"sqlite:///{tmp_path / 'history.db'}"
    PredictionHistory(url).record(STATS, RED_WIN)

    entries = PredictionHistory(url).latest()

    assert len(entries) == 1
    assert entries[0].blue_wins is False


def test_clear_removes_everything(history: PredictionHistory):
    history.record(STATS, BLUE_WIN)

    history.clear()

    assert history.latest() == []
