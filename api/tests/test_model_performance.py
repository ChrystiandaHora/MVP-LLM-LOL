"""Barreira de implantação: um modelo só entra em produção se passar por aqui.

Para validar um modelo candidato antes de substituir o atual:
    MODEL_PATH=caminho/novo_model.pkl pytest api/tests/test_model_performance.py
"""
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

from conftest import GOLDEN_TEST_PATH
from features import FEATURES, TARGET
from predictor import Predictor

# Requisitos de desempenho. O dataset tem teto conhecido perto de 73% de acurácia.
MIN_ACCURACY = 0.70
MIN_F1 = 0.70
MIN_GAIN_OVER_BASELINE = 0.15


@pytest.fixture(scope="module")
def golden() -> pd.DataFrame:
    return pd.read_csv(GOLDEN_TEST_PATH)


@pytest.fixture(scope="module")
def predicted(predictor: Predictor, golden: pd.DataFrame):
    return predictor.predict_batch(golden[list(FEATURES)])


def test_accuracy_meets_requirement(golden, predicted):
    assert accuracy_score(golden[TARGET], predicted) >= MIN_ACCURACY


def test_f1_meets_requirement(golden, predicted):
    assert f1_score(golden[TARGET], predicted) >= MIN_F1


def test_model_beats_majority_class_baseline(golden, predicted):
    X, y = golden[list(FEATURES)], golden[TARGET]
    baseline = DummyClassifier(strategy="most_frequent").fit(X, y)

    gain = accuracy_score(y, predicted) - accuracy_score(y, baseline.predict(X))

    assert gain >= MIN_GAIN_OVER_BASELINE
