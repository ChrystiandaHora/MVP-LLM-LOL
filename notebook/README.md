# Notebook

`mvp_lol_10min.ipynb` é a entrega oficial do ML: o mesmo roteiro de `ml/train.py`, mas
autocontido (a construção dos atributos está em células do próprio notebook), para rodar
no Colab sem nenhum arquivo do repositório.

- No Colab, o notebook lê o CSV pela URL raw do GitHub (o repositório precisa estar público) e
  instala o scikit-learn 1.7.2, a mesma versão da API.
- Rodando dentro do repositório, ele usa a cópia de `data/` (o SHA-256 é conferido nos
  dois casos). Rodou em cerca de 50 s.

## Rodar localmente

Com o ambiente do projeto criado e ativado (veja o README principal):

```bash
pip install ipykernel matplotlib
```

Abra o notebook no VS Code (ou Jupyter) com o kernel da `.venv` e use
"Restart Kernel and Run All".

## Levar para o Colab

1. Colab > Arquivo > Fazer upload de notebook > `mvp_lol_10min.ipynb`.
2. Ambiente de execução > Reiniciar e executar tudo (sem erros, do início ao fim).
3. Arquivo > Salvar uma cópia no GitHub, neste caminho e com as saídas das células.

## Atualizar o modelo da aplicação

O notebook grava os arquivos em `modelo_exportado/`, pasta que o git ignora, e no Colab também baixa um `.zip` com eles. Copie `model.pkl`, `model.pkl.sha256` e `model.json` para `api/models/` e `golden_test.csv` para `api/tests/data/`, e depois rode `pytest`. Com as mesmas versões, o notebook reproduz o modelo atual (mesmas
métricas e o mesmo conjunto de teste).
