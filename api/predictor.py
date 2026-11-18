"""Preditor do vencedor da partida: única porta de entrada para o modelo.

A API e os testes de desempenho usam esta mesma interface, então o que é testado
é exatamente o que roda em produção. O arquivo do modelo é um Pipeline do
scikit-learn (transformação + classificador), por isso a escala dos dados fica
dentro do modelo e não precisa ser repetida aqui.

Explicação da previsão (independente do algoritmo): o impacto de um fator é
quanto a chance do azul muda em relação a esse fator estar "empatado".
"""
from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CHECKSUM_SUFFIX = ".sha256"
BLUE_CLASS = 1
# Valor que representa "empate" em cada fator. Primeiro abate é 0/1 (vermelho/azul):
# o meio-termo 0.5 representa "não sabemos quem fez".
NEUTRAL_VALUES = {"first_blood": 0.5}


class ModelIntegrityError(Exception):
    """O arquivo do modelo não confere com o hash esperado ou o hash está ausente."""


@dataclass(frozen=True)
class Contribution:
    feature: str
    impact: float  # variação na chance do azul (-1 a 1); positivo favorece o azul


@dataclass(frozen=True)
class Prediction:
    blue_wins: bool
    probability: float  # probabilidade da classe prevista, entre 0.5 e 1.0
    blue_probability: float
    contributions: tuple[Contribution, ...]


def _feature_names(pipeline) -> tuple[str, ...]:
    """Nomes das colunas vistas no treino.

    Com o primeiro passo "passthrough" o Pipeline não expõe feature_names_in_;
    nesse caso os nomes estão no próprio classificador (último passo).
    """
    for estimator in (pipeline, pipeline[-1]):
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None:
            return tuple(names)
    raise ValueError("O modelo não registra os nomes dos atributos; treine-o com um DataFrame.")


class Predictor:
    def __init__(self, pipeline) -> None:
        self._pipeline = pipeline
        self._features = _feature_names(pipeline)
        self._blue_index = list(pipeline.classes_).index(BLUE_CLASS)

    @classmethod
    def load(cls, model_path: Path) -> Predictor:
        """Carrega o modelo somente se o SHA-256 bater com o arquivo `<modelo>.sha256`.

        Desserializar pickle executa código: o hash impede carregar um arquivo
        corrompido ou trocado sem que o hash também tenha sido atualizado.
        """
        checksum_path = model_path.with_name(model_path.name + CHECKSUM_SUFFIX)
        if not checksum_path.is_file():
            raise ModelIntegrityError(f"Hash ausente: {checksum_path.name}")

        expected = checksum_path.read_text().strip()
        actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if not hmac.compare_digest(expected, actual):
            raise ModelIntegrityError(f"Hash não confere para {model_path.name}")

        return cls(joblib.load(model_path))

    @property
    def features(self) -> tuple[str, ...]:
        return self._features

    def predict(self, stats: Mapping[str, float]) -> Prediction:
        """Prevê o vencedor e explica o peso de cada fator, numa única chamada ao modelo.

        A classe vem de predict_proba para que vencedor e probabilidade nunca
        se contradigam (no SVM, predict e predict_proba podem divergir).
        """
        self._check_fields(stats.keys())
        match = {name: stats[name] for name in self._features}
        neutralized = [{**match, name: NEUTRAL_VALUES.get(name, 0)} for name in self._features]

        blue = self._blue_probabilities([match, *neutralized])
        blue_probability = float(blue[0])
        blue_wins = blue_probability >= 0.5

        return Prediction(
            blue_wins=blue_wins,
            probability=blue_probability if blue_wins else 1.0 - blue_probability,
            blue_probability=blue_probability,
            contributions=tuple(
                Contribution(feature=name, impact=float(blue[0] - without))
                for name, without in zip(self._features, blue[1:])
            ),
        )

    def curve(self, stats: Mapping[str, float], feature: str, values: Sequence[float]) -> list[float]:
        """Chance do azul para cada valor de `feature`, mantendo os demais fatores."""
        self._check_fields(stats.keys())
        if feature not in self._features:
            raise ValueError(f"Atributo desconhecido: {feature}")
        match = {name: stats[name] for name in self._features}
        return [float(p) for p in self._blue_probabilities([{**match, feature: v} for v in values])]

    def predict_batch(self, frame: pd.DataFrame) -> np.ndarray:
        """Prevê várias partidas de uma vez (usado pelo teste de desempenho)."""
        self._check_fields(frame.columns)
        probabilities = self._pipeline.predict_proba(frame[list(self._features)])
        return (probabilities[:, self._blue_index] >= 0.5).astype(int)

    def _blue_probabilities(self, rows: list[Mapping[str, float]]) -> np.ndarray:
        frame = pd.DataFrame(rows, columns=list(self._features))
        return self._pipeline.predict_proba(frame)[:, self._blue_index]

    def _check_fields(self, received: Iterable[str]) -> None:
        received = set(received)
        missing = [name for name in self._features if name not in received]
        unknown = sorted(received - set(self._features))
        if missing:
            raise ValueError(f"Atributos ausentes: {', '.join(missing)}")
        if unknown:
            raise ValueError(f"Atributos desconhecidos: {', '.join(unknown)}")
