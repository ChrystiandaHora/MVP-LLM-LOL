import os
from pathlib import Path

import pytest

from history import PredictionHistory
from predictor import Predictor

API_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = API_DIR / "models" / "model.pkl"
MODEL_INFO_PATH = API_DIR / "models" / "model.json"
GOLDEN_TEST_PATH = Path(__file__).resolve().parent / "data" / "golden_test.csv"


@pytest.fixture(scope="session")
def model_path() -> Path:
    """Modelo sob teste. MODEL_PATH permite validar um modelo candidato antes de implantá-lo."""
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


@pytest.fixture(scope="session")
def predictor(model_path: Path) -> Predictor:
    return Predictor.load(model_path)


@pytest.fixture
def history(tmp_path: Path) -> PredictionHistory:
    return PredictionHistory(f"sqlite:///{tmp_path / 'history.db'}")


@pytest.fixture
def even_match() -> dict:
    return {
        "gold_diff": 0,
        "xp_diff": 0,
        "kills_diff": 0,
        "dragons_diff": 0,
        "heralds_diff": 0,
        "towers_diff": 0,
        "first_blood": 0,
    }
