"""Contratos de entrada e saída da API, validados pelo Pydantic.

Os limites foram definidos a partir do dataset (aos 10 minutos a diferença de ouro
fica entre cerca de -11 mil e +11 mil, só existe um dragão e um arauto possíveis
etc.), com folga, para recusar valores impossíveis antes de chegarem ao modelo.
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Fatores contínuos que o simulador pode variar para desenhar a curva de chance.
CurveFeature = Literal["gold_diff", "xp_diff", "kills_diff", "towers_diff"]
FIRST_BLOOD_VALUES = (0, 0.5, 1)


class MatchStats(BaseModel):
    """Diferenças do time azul em relação ao vermelho aos 10 minutos de partida."""

    model_config = ConfigDict(extra="forbid", strict=True)

    gold_diff: int = Field(ge=-20_000, le=20_000, description="Ouro do azul menos ouro do vermelho")
    xp_diff: int = Field(ge=-20_000, le=20_000, description="Experiência do azul menos a do vermelho")
    kills_diff: int = Field(ge=-30, le=30, description="Abates do azul menos abates do vermelho")
    dragons_diff: int = Field(ge=-1, le=1, description="1 se o azul pegou o dragão, -1 se o vermelho, 0 se ninguém")
    heralds_diff: int = Field(ge=-1, le=1, description="1 se o azul pegou o Arauto, -1 se o vermelho, 0 se ninguém")
    towers_diff: int = Field(ge=-5, le=5, description="Torres derrubadas pelo azul menos pelo vermelho")
    first_blood: float = Field(
        ge=0, le=1, description="1 se o azul fez o primeiro abate, 0 se foi o vermelho, 0.5 se ainda não houve"
    )

    @field_validator("first_blood")
    @classmethod
    def first_blood_is_a_known_side(cls, value: float) -> float:
        # O modelo foi treinado com 0/1; 0.5 é o meio-termo que o preditor já usa como "ninguém".
        if value not in FIRST_BLOOD_VALUES:
            raise ValueError("Use 1 (azul), 0 (vermelho) ou 0.5 (ninguém)")
        return value


class ContributionOut(BaseModel):
    feature: str = Field(description="Nome técnico do fator")
    label: str = Field(description="Nome do fator para exibição")
    impact: float = Field(description="Quanto o fator mudou a chance do azul (-1 a 1); positivo favorece o azul")


class PredictionResponse(BaseModel):
    blue_wins: bool = Field(description="True se o modelo prevê vitória do time azul")
    winner: str = Field(description="Time previsto como vencedor")
    probability: float = Field(description="Confiança do modelo na previsão (0.5 a 1.0)")
    blue_probability: float = Field(description="Chance de vitória do time azul (0 a 1)")
    contributions: list[ContributionOut] = Field(description="Peso de cada fator na previsão")


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    stats: MatchStats
    feature: CurveFeature = Field(description="Fator variado para desenhar a curva de chance")


class CurveOut(BaseModel):
    feature: str
    values: list[int] = Field(description="Valores testados do fator")
    blue_probability: list[float] = Field(description="Chance do azul para cada valor")


class SimulateResponse(BaseModel):
    prediction: PredictionResponse
    curve: CurveOut


class HistoryQuery(BaseModel):
    limit: int = Field(default=10, ge=1, le=100, description="Quantidade de previsões retornadas")


class HistoryEntryOut(BaseModel):
    id: int
    created_at: datetime
    stats: dict[str, int | float]
    blue_wins: bool
    winner: str
    probability: float


class HistoryResponse(BaseModel):
    entries: list[HistoryEntryOut]


class ComparisonRow(BaseModel):
    algorithm: str
    cv_accuracy: float
    params: dict[str, str]


class ModelInfo(BaseModel):
    """Metadados gravados pelo treino em models/model.json."""

    algorithm: str
    params: dict[str, str]
    features: list[str]
    trained_at: str
    sklearn_version: str
    n_train: int
    n_test: int
    cv_folds: int
    test_metrics: dict[str, float]
    confusion_matrix: list[list[int]]
    baseline_accuracy: float
    comparison: list[ComparisonRow]


class HealthResponse(BaseModel):
    status: str = Field(description="'ok' quando a API está no ar com o modelo carregado")


class ErrorResponse(BaseModel):
    message: str
