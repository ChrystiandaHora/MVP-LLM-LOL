"""API do MVP: prevê o vencedor da partida, explica a previsão e guarda o histórico.

Rodar (na raiz do projeto):
    python api/app.py
Documentação Swagger em http://localhost:5050/openapi/swagger
"""
import logging
import os
from pathlib import Path

from flask import redirect
from flask_cors import CORS
from flask_openapi3 import Info, OpenAPI, Tag

from history import HistoryEntry, PredictionHistory
from predictor import Prediction, Predictor
from schemas import (
    ContributionOut,
    CurveOut,
    ErrorResponse,
    HealthResponse,
    HistoryEntryOut,
    HistoryQuery,
    HistoryResponse,
    MatchStats,
    ModelInfo,
    PredictionResponse,
    SimulateRequest,
    SimulateResponse,
)

API_DIR = Path(__file__).resolve().parent
MODEL_PATH = API_DIR / "models" / "model.pkl"
MODEL_INFO_PATH = API_DIR / "models" / "model.json"
DEFAULT_DB_PATH = API_DIR / "data" / "history.db"

# 5000 é ocupada pelo AirPlay Receiver no macOS.
PORT = int(os.environ.get("PORT", "5050"))
# Front-end aberto localmente (arquivo ou servidor estático); ajuste em produção.
ALLOWED_ORIGINS = os.environ.get("ALLOWED_ORIGINS", "*").split(",")

WINNER_LABELS = {True: "Time Azul", False: "Time Vermelho"}
FEATURE_LABELS = {
    "gold_diff": "Ouro",
    "xp_diff": "Experiência",
    "kills_diff": "Abates",
    "dragons_diff": "Dragão",
    "heralds_diff": "Arauto",
    "towers_diff": "Torres",
    "first_blood": "Primeiro abate",
}
# Valores percorridos pela curva do simulador: (início, fim, passo).
CURVE_RANGES = {
    "gold_diff": (-10_000, 10_000, 500),
    "xp_diff": (-10_000, 10_000, 500),
    "kills_diff": (-15, 15, 1),
    "towers_diff": (-4, 4, 1),
}

log = logging.getLogger(__name__)

prediction_tag = Tag(name="Predição", description="Previsão e simulação do vencedor da partida")
history_tag = Tag(name="Histórico", description="Previsões registradas")
model_tag = Tag(name="Modelo", description="Informações sobre o modelo em produção")
docs_tag = Tag(name="Documentação", description="Swagger e saúde da API")


def to_response(prediction: Prediction) -> PredictionResponse:
    return PredictionResponse(
        blue_wins=prediction.blue_wins,
        winner=WINNER_LABELS[prediction.blue_wins],
        probability=round(prediction.probability, 4),
        blue_probability=round(prediction.blue_probability, 4),
        contributions=[
            ContributionOut(feature=c.feature, label=FEATURE_LABELS.get(c.feature, c.feature), impact=round(c.impact, 4))
            for c in prediction.contributions
        ],
    )


def to_history_out(entry: HistoryEntry) -> HistoryEntryOut:
    return HistoryEntryOut(
        id=entry.id,
        created_at=entry.created_at,
        stats=entry.stats,
        blue_wins=entry.blue_wins,
        winner=WINNER_LABELS[entry.blue_wins],
        probability=round(entry.probability, 4),
    )


def load_model_info(path: Path) -> ModelInfo | None:
    if not path.is_file():
        log.warning("Metadados do modelo não encontrados em %s", path)
        return None
    return ModelInfo.model_validate_json(path.read_text())


def create_app(predictor: Predictor, history: PredictionHistory, model_info_path: Path = MODEL_INFO_PATH) -> OpenAPI:
    app = OpenAPI(__name__, info=Info(title="MVP LoL 10 minutos", version="2.0.0"))
    CORS(app, origins=ALLOWED_ORIGINS)
    model_info = load_model_info(model_info_path)

    @app.get("/", tags=[docs_tag])
    def home():
        """Redireciona para a documentação Swagger."""
        return redirect("/openapi/swagger")

    @app.get("/health", tags=[docs_tag], responses={200: HealthResponse})
    def health():
        """Indica que a API está no ar com o modelo carregado (usado pelo Docker)."""
        return HealthResponse(status="ok").model_dump(), 200

    @app.post("/predict", tags=[prediction_tag], responses={200: PredictionResponse, 422: ErrorResponse})
    def predict(body: MatchStats):
        """Prevê o vencedor, explica o peso de cada fator e registra no histórico."""
        stats = body.model_dump()
        prediction = predictor.predict(stats)
        history.record(stats, prediction)
        log.info("Predição registrada: azul_vence=%s prob=%.3f", prediction.blue_wins, prediction.probability)
        return to_response(prediction).model_dump(), 200

    @app.post("/simulate", tags=[prediction_tag], responses={200: SimulateResponse, 422: ErrorResponse})
    def simulate(body: SimulateRequest):
        """Previsão ao vivo para o simulador, com a curva de chance do fator escolhido. Não grava histórico."""
        stats = body.stats.model_dump()
        start, stop, step = CURVE_RANGES[body.feature]
        values = list(range(start, stop + step, step))
        response = SimulateResponse(
            prediction=to_response(predictor.predict(stats)),
            curve=CurveOut(
                feature=body.feature,
                values=values,
                blue_probability=[round(p, 4) for p in predictor.curve(stats, body.feature, values)],
            ),
        )
        return response.model_dump(), 200

    @app.get("/history", tags=[history_tag], responses={200: HistoryResponse})
    def list_history(query: HistoryQuery):
        """Previsões registradas, das mais recentes para as mais antigas."""
        entries = [to_history_out(e) for e in history.latest(query.limit)]
        return HistoryResponse(entries=entries).model_dump(mode="json"), 200

    @app.delete("/history", tags=[history_tag], responses={204: None})
    def clear_history():
        """Apaga todas as previsões registradas."""
        history.clear()
        return "", 204

    @app.get("/model", tags=[model_tag], responses={200: ModelInfo, 404: ErrorResponse})
    def describe_model():
        """Algoritmo, hiperparâmetros, métricas no teste e comparação dos algoritmos avaliados."""
        if model_info is None:
            return ErrorResponse(message="Metadados do modelo indisponíveis").model_dump(), 404
        return model_info.model_dump(), 200

    return app


def build_app() -> OpenAPI:
    """Fábrica usada pelo gunicorn no Docker: `gunicorn "app:build_app()"`."""
    logging.basicConfig(level=logging.INFO)
    database_url = os.environ.get("HISTORY_DB_URL")
    if database_url is None:
        DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        database_url = f"sqlite:///{DEFAULT_DB_PATH}"
    return create_app(Predictor.load(MODEL_PATH), PredictionHistory(database_url))


if __name__ == "__main__":
    build_app().run(port=PORT, debug=False)
