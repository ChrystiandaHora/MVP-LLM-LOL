# API do MVP em três etapas:
#   base    -> Python + dependências de produção
#   test    -> roda o PyTest (preditor, API e barreira de desempenho do modelo)
#   runtime -> imagem final, só com o necessário para servir a API
# A etapa runtime copia um arquivo gerado pela etapa test: se algum teste falhar,
# a imagem não é construída e o modelo ruim não chega a ser implantado.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt


FROM base AS test
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
COPY pyproject.toml .
COPY ml/features.py ml/features.py
COPY api/ api/
RUN pytest -q -p no:cacheprovider && touch /tmp/tests-passed


FROM base AS runtime
COPY --from=test /tmp/tests-passed /tmp/tests-passed
COPY api/app.py api/predictor.py api/schemas.py api/history.py ./
COPY api/models/ models/

# Pasta do banco SQLite do histórico (montada como volume no compose).
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p /app/data \
    && chown appuser:appuser /app/data
USER appuser

ENV PORT=5050 \
    HISTORY_DB_URL=sqlite:////app/data/history.db
EXPOSE 5050

HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:5050/health').status == 200 else 1)"

CMD ["gunicorn", "--bind", "0.0.0.0:5050", "--workers", "2", "--access-logfile", "-", "app:build_app()"]
