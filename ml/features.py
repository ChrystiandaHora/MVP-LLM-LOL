"""Transforma o CSV bruto do Kaggle nos atributos usados pelo modelo.

Todos os atributos são diferenças do ponto de vista do time azul (azul - vermelho),
os mesmos campos que o usuário preenche no formulário.
O identificador `gameId` é descartado: não tem valor preditivo e identifica a partida.
"""
import pandas as pd

TARGET = "blue_wins"

FEATURES = (
    "gold_diff",
    "xp_diff",
    "kills_diff",
    "dragons_diff",
    "heralds_diff",
    "towers_diff",
    "first_blood",
)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Recebe o dataset bruto e devolve apenas os atributos do modelo e o alvo."""
    return pd.DataFrame(
        {
            "gold_diff": raw["blueGoldDiff"],
            "xp_diff": raw["blueExperienceDiff"],
            "kills_diff": raw["blueKills"] - raw["redKills"],
            "dragons_diff": raw["blueDragons"] - raw["redDragons"],
            "heralds_diff": raw["blueHeralds"] - raw["redHeralds"],
            "towers_diff": raw["blueTowersDestroyed"] - raw["redTowersDestroyed"],
            "first_blood": raw["blueFirstBlood"],
            TARGET: raw["blueWins"],
        }
    )
