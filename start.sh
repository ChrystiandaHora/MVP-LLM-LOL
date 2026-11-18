#!/usr/bin/env bash
# Sobe o MVP no Docker escolhendo portas livres no host.
# Tenta FRONT_PORT/API_PORT (padrão 8080/5050); se a porta estiver ocupada por
# outro programa, avança até achar uma livre. Grava as portas escolhidas no .env.
set -euo pipefail
cd "$(dirname "$0")"

MAX_TRIES=50

# Derruba a versão anterior deste projeto para liberar as portas que ele mesmo usa.
docker compose down --remove-orphans >/dev/null 2>&1 || true

port_in_use() {
  lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

free_port() {
  local port=$1
  local tries=0
  while port_in_use "$port"; do
    port=$((port + 1))
    tries=$((tries + 1))
    if [ "$tries" -ge "$MAX_TRIES" ]; then
      echo "Nenhuma porta livre encontrada a partir de $1." >&2
      exit 1
    fi
  done
  echo "$port"
}

FRONT_PORT=$(free_port "${FRONT_PORT:-8080}")
API_PORT=$(free_port "${API_PORT:-5050}")
if [ "$API_PORT" = "$FRONT_PORT" ]; then
  API_PORT=$(free_port $((API_PORT + 1)))
fi

printf 'FRONT_PORT=%s\nAPI_PORT=%s\n' "$FRONT_PORT" "$API_PORT" > .env

echo "Portas escolhidas: front=$FRONT_PORT api=$API_PORT"
docker compose up --build -d

echo
echo "Front-end: http://localhost:$FRONT_PORT"
echo "Swagger:   http://localhost:$API_PORT/openapi/swagger"
echo "Para desligar: docker compose down"
