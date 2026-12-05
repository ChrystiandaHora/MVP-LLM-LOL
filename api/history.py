"""Histórico das previsões feitas pela aplicação, persistido em SQLite (SQLAlchemy).

Guarda apenas as estatísticas numéricas da partida e o resultado: nenhum dado
pessoal ou identificador de jogador entra no banco.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, Integer, Text, create_engine, delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from predictor import Prediction

DEFAULT_LIMIT = 10
MAX_LIMIT = 100


class _Base(DeclarativeBase):
    pass


class _PredictionRow(_Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    stats_json: Mapped[str] = mapped_column(Text)
    blue_wins: Mapped[bool] = mapped_column(Boolean)
    probability: Mapped[float] = mapped_column(Float)


@dataclass(frozen=True)
class HistoryEntry:
    id: int
    created_at: datetime
    stats: dict[str, int | float]
    blue_wins: bool
    probability: float


class PredictionHistory:
    def __init__(self, database_url: str) -> None:
        self._engine = create_engine(database_url)
        self._create_tables()

    def _create_tables(self) -> None:
        """Cria a tabela se não existir.

        Vários workers do gunicorn iniciam juntos: dois podem ver o banco vazio e
        tentar criar a tabela ao mesmo tempo. Quem perder a corrida recebe
        "already exists" e apenas confere de novo.
        """
        try:
            _Base.metadata.create_all(self._engine)
        except OperationalError as error:
            if "already exists" not in str(error):
                raise
            _Base.metadata.create_all(self._engine)

    def record(self, stats: Mapping[str, int], prediction: Prediction) -> HistoryEntry:
        row = _PredictionRow(
            created_at=datetime.now(timezone.utc),
            stats_json=json.dumps(dict(stats), sort_keys=True),
            blue_wins=prediction.blue_wins,
            probability=prediction.probability,
        )
        with Session(self._engine, expire_on_commit=False) as session:
            session.add(row)
            session.commit()
        return _to_entry(row)

    def latest(self, limit: int = DEFAULT_LIMIT) -> list[HistoryEntry]:
        """Previsões mais recentes primeiro."""
        limit = max(1, min(limit, MAX_LIMIT))
        query = select(_PredictionRow).order_by(_PredictionRow.id.desc()).limit(limit)
        with Session(self._engine) as session:
            return [_to_entry(row) for row in session.scalars(query)]

    def clear(self) -> None:
        with Session(self._engine) as session:
            session.execute(delete(_PredictionRow))
            session.commit()


def _as_utc(moment: datetime) -> datetime:
    """O SQLite não guarda fuso horário; tudo é gravado em UTC."""
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _to_entry(row: _PredictionRow) -> HistoryEntry:
    return HistoryEntry(
        id=row.id,
        created_at=_as_utc(row.created_at),
        stats=json.loads(row.stats_json),
        blue_wins=row.blue_wins,
        probability=row.probability,
    )
