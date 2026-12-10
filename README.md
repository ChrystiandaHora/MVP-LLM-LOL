# Quem vence a partida? LoL aos 10 minutos

MVP da pós-graduação PUC-Rio: um classificador que, a partir das estatísticas dos
10 primeiros minutos de uma partida ranqueada de League of Legends, prevê se o
**time azul vence**.

- **Notebook (Colab):** [abrir no Colab](https://colab.research.google.com/github/ChrystiandaHora/MVP-LLM-LOL/blob/main/notebook/mvp_lol_10min.ipynb)
- **Vídeo (até 3 min):** [assistir no YouTube](https://youtu.be/HKYOUuApDsg)

## Dataset

[League of Legends Diamond Ranked Games (10 min)](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min):
9.879 partidas, 38 atributos, alvo `blueWins`, classes balanceadas (cerca de 50/50).
Cópia em `data/high_diamond_ranked_10min.csv`
(SHA-256 `82b2e23279097c2dac616e966eb2911711c428d41b6382b4cdb15da4892f9ca6`).

O modelo usa 7 atributos, todos como diferença azul − vermelho, que são os mesmos
campos do formulário: ouro, experiência, abates, dragão, arauto, torres e primeiro abate.

## Resultado atual

| Algoritmo   | Acurácia CV (10 folds) | Melhor configuração                        |
|-------------|------------------------|--------------------------------------------|
| **SVM**     | **0,731**              | kernel linear, C=10, padronização          |
| KNN         | 0,729                  | k=29, euclidiana, padronização             |
| Naive Bayes | 0,729                  | var_smoothing=1e-5, sem transformação      |
| Árvore      | 0,727                  | entropia, profundidade 6, folha ≥ 100      |

Modelo escolhido: SVM. **No conjunto de teste:** acurácia 0,728 e F1 0,730, contra 0,501 do baseline (classe majoritária).

## Funcionalidades

- **Simulador ao vivo:** controles deslizantes e botões atualizam a chance de vitória
  enquanto você mexe, com uma barra de "cabo de guerra" entre os times.
- **Por que essa previsão?** O peso de cada fator, ou seja, quanto ele muda a chance do
  azul em relação a estar empatado. O método funciona com qualquer algoritmo.
- **Curva de chance:** a chance do azul conforme o ouro, a experiência, os abates ou
  as torres variam, com um marcador na partida atual.
- **Histórico:** as previsões registradas ficam salvas em SQLite (SQLAlchemy).
- **Sobre o modelo:** algoritmo, hiperparâmetros, métricas no teste, matriz de
  confusão e comparação dos 4 algoritmos.

### Rotas da API

| Método | Rota        | Função                                                 |
|--------|-------------|--------------------------------------------------------|
| POST   | `/predict`  | Prevê, explica e **registra** no histórico              |
| POST   | `/simulate` | Previsão e curva para o simulador (não registra)        |
| GET    | `/history`  | Últimas previsões (`?limit=1..100`)                     |
| DELETE | `/history`  | Apaga o histórico                                      |
| GET    | `/model`    | Metadados do modelo (gerados pelo treino em `model.json`) |
| GET    | `/health`   | Saúde da API (usado pelo Docker)                       |

## Estrutura

```
data/        dataset bruto
ml/          treino local (mesmo roteiro do notebook)
notebook/    notebook do Colab (entrega oficial do ML)
api/         back-end Flask: carrega o modelo e expõe POST /predict
  models/    model.pkl (Pipeline scaler + modelo) e o SHA-256
  tests/     PyTest: preditor, API e barreira de desempenho
front/       HTML, CSS e JS do formulário (+ Dockerfile e nginx.conf)
docs/        reflexão sobre software seguro
Dockerfile           imagem da API (testa antes de gerar a imagem)
docker-compose.yml   sobe API + front com um comando
```

## Como rodar com Docker (recomendado)

Pré-requisito: [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado e aberto.

```bash
./start.sh
```

O script confere se as portas 8080 (front) e 5050 (API) estão livres. Se outro
programa ou contêiner estiver usando alguma delas, ele escolhe a próxima livre
(8081, 5051...), grava no `.env` e mostra os endereços no final.

- Front-end: http://localhost:8080
- API: http://localhost:5050 (Swagger em http://localhost:5050/openapi/swagger)

Sem o script, `docker compose up --build` usa as portas do `.env` (veja `.env.example`)
ou as padrão. O front chama a API pelo proxy `/api` do nginx, então funciona em
qualquer porta.

O build da API **roda o PyTest antes de gerar a imagem**: se o modelo não atingir os
requisitos de desempenho, o build falha e a API não sobe. Para desligar: `Ctrl + C`
e depois `docker compose down`.

| Contêiner | Imagem base           | Função                                         |
|-----------|-----------------------|------------------------------------------------|
| `api`     | `python:3.12-slim`    | Flask + gunicorn, carrega o `model.pkl`        |
| `front`   | `nginx:1.27-alpine`   | Serve o HTML/CSS/JS com cabeçalhos de segurança |

## Como rodar sem Docker

Testado com **Python 3.12** em macOS. Todos os comandos rodam a partir da pasta raiz do
projeto. Se o app estiver rodando no Docker, desligue antes (`docker compose down`),
porque a API local usa a mesma porta 5050.

**1. Baixar o projeto e criar o ambiente** (cerca de 2 minutos)

```bash
git clone https://github.com/ChrystiandaHora/MVP-LLM-LOL.git
cd MVP-LLM-LOL
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

**2. (Opcional) Gerar o modelo de novo** (cerca de 1 minuto)

O repositório já traz o modelo treinado em `api/models/`. Para gerá-lo do zero:

```bash
python ml/train.py
```

O script faz o mesmo processo do notebook (holdout, validação cruzada, GridSearch dos
4 algoritmos) e grava o resultado no lugar de onde a API lê:
`api/models/model.pkl` (Pipeline), `model.pkl.sha256` (hash conferido pela API),
`model.json` (métricas exibidas no front) e `api/tests/data/golden_test.csv`
(conjunto de teste usado pelo PyTest). Com a semente fixa, o modelo gerado é idêntico
ao do repositório: acurácia 0,7277 e F1 0,7302 no teste.

**3. Validar o modelo com o PyTest** (alguns segundos)

```bash
pytest
```

Devem passar 39 testes. Os de `api/tests/test_model_performance.py` são a barreira de
desempenho: se o modelo não atingir os requisitos, eles falham e o modelo não deve
ir para a API.

**4. Subir a API** (deixe este terminal aberto)

```bash
python api/app.py
```

A API fica em http://localhost:5050 (`/health` responde `{"status":"ok"}`). Ela só
carrega o `model.pkl` se o hash bater. Se você gerar um modelo novo com a API no ar,
reinicie a API para ela carregar o arquivo novo.

**5. Abrir o front-end**

Abra o arquivo `front/index.html` no navegador (duplo clique ou arrastar para a
janela). Aberto direto do disco, o front chama a API em `http://localhost:5050`, por
isso a API precisa estar nessa porta. Mexa nos controles para ver a chance mudar e
use **Registrar previsão** para gravar no histórico.

**Para desligar:** `Ctrl + C` no terminal da API e depois `deactivate`.

> No macOS, a porta 5000 é ocupada pelo AirPlay; por isso a API usa a 5050.

## Licença

Código sob a [licença MIT](LICENSE). O dataset é de terceiros (Kaggle) e segue a
licença do autor original. League of Legends é marca da Riot Games; este projeto
acadêmico não tem afiliação com ela.

## Teste de desempenho do modelo

`api/tests/test_model_performance.py` exige do modelo, no conjunto de teste
separado no holdout (`api/tests/data/golden_test.csv`), as seguintes métricas:

- acurácia ≥ 0,70
- F1 ≥ 0,70
- pelo menos 15 pontos acima do `DummyClassifier`

Para validar um modelo candidato antes de trocá-lo:

```bash
MODEL_PATH=caminho/novo/model.pkl pytest api/tests/test_model_performance.py
```
