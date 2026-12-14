# Quem vence a partida? LoL aos 10 minutos

Com os dados dos 10 primeiros minutos de uma partida ranqueada de League of Legends,
o modelo prevê se o **time azul vence**. MVP da pós-graduação em Engenharia de
Software da PUC-Rio.

- **Notebook:** [abrir no Colab](https://colab.research.google.com/github/ChrystiandaHora/MVP-LLM-LOL/blob/main/notebook/mvp_lol_10min.ipynb)
- **Vídeo (2:52):** [assistir no YouTube](https://youtu.be/HKYOUuApDsg)

## Resultado

|                        | Acurácia no teste | F1        |
|------------------------|-------------------|-----------|
| **SVM (modelo final)** | **72,8%**         | **73,0%** |
| Chute (baseline)       | 50,1%             | –         |

- **Dados:** [Kaggle](https://www.kaggle.com/datasets/bobbyscience/league-of-legends-diamond-ranked-games-10-min), 9.879 partidas do elo Diamante.
- **Atributos:** 7 diferenças entre os times (ouro, experiência, abates, dragão, arauto, torres e primeiro abate).
- **Escolha:** KNN, Árvore, Naive Bayes e SVM, comparados por validação cruzada de 10 partes com GridSearch.

<details>
<summary>Comparação dos 4 algoritmos</summary>

| Algoritmo   | Acurácia CV | Melhor configuração                   |
|-------------|-------------|---------------------------------------|
| **SVM**     | **0,731**   | kernel linear, C=10, padronização     |
| KNN         | 0,729       | k=29, euclidiana, padronização        |
| Naive Bayes | 0,729       | var_smoothing=1e-5, sem transformação |
| Árvore      | 0,727       | entropia, profundidade 6, folha ≥ 100 |

</details>

## Rodar com Docker

Com o [Docker Desktop](https://www.docker.com/products/docker-desktop/) aberto:

```bash
./start.sh
```

Abra **http://localhost:8080**. O build roda os testes antes: se o modelo não passar,
a API não sobe. Para desligar: `docker compose down`.

## Rodar sem Docker

Python 3.12. Se o app estiver no Docker, desligue antes (a API usa a mesma porta 5050).

```bash
# 1. Baixar e instalar (~2 min)
git clone https://github.com/ChrystiandaHora/MVP-LLM-LOL.git
cd MVP-LLM-LOL
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. (Opcional) Treinar o modelo de novo (~1 min); sai idêntico ao do repositório
python ml/train.py

# 3. Rodar os testes: devem passar 39
pytest

# 4. Subir a API em http://localhost:5050 (deixe este terminal aberto)
python api/app.py
```

**5.** Abra `front/index.html` no navegador.

Para desligar: `Ctrl + C` e `deactivate`. Se treinar de novo com a API no ar, reinicie a API.

## Testes de desempenho

`api/tests/test_model_performance.py` reprova o modelo que, no conjunto de teste, não alcance:

- acurácia ≥ 0,70
- F1 ≥ 0,70
- 15 pontos acima do chute (`DummyClassifier`)

Para testar um modelo novo antes de trocar: `MODEL_PATH=caminho/model.pkl pytest api/tests/test_model_performance.py`

## O que o app faz

- **Simulador:** mexa no ouro, nos abates, no dragão... e a chance muda na hora.
- **Por que essa previsão?** Quanto cada fator pesou.
- **Curva de chance, Histórico e Sobre o modelo.**

<details>
<summary>Rotas da API</summary>

| Método | Rota        | Função                                     |
|--------|-------------|--------------------------------------------|
| POST   | `/predict`  | Prevê, explica e registra no histórico     |
| POST   | `/simulate` | Previsão e curva para o simulador          |
| GET    | `/history`  | Últimas previsões (`?limit=1..100`)        |
| DELETE | `/history`  | Apaga o histórico                          |
| GET    | `/model`    | Métricas e configuração do modelo          |
| GET    | `/health`   | Saúde da API                               |

</details>

## Estrutura

```
notebook/   notebook do Colab (entrega do ML)
ml/         treino local, mesmo processo do notebook
api/        back-end Flask, modelo (models/) e testes (tests/)
front/      HTML, CSS e JavaScript
data/       dataset
docs/       reflexão sobre software seguro
```

## Segurança

Resumo em [docs/seguranca.md](docs/seguranca.md): coluna identificadora descartada,
validação estrita das entradas e hash do modelo conferido antes de carregá-lo.

## Licença

Código sob a [licença MIT](LICENSE). Dataset do Kaggle, com a licença do autor.
League of Legends é marca da Riot Games; projeto acadêmico sem afiliação.
