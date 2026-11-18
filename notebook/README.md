# Notebook

Aqui entra o `mvp_lol_10min.ipynb`, salvo pelo Colab (Arquivo > Salvar uma cópia no GitHub).

O roteiro é o mesmo de `ml/train.py`. No notebook, o dataset deve ser lido pela URL raw
deste repositório, por exemplo:

```python
URL = "https://raw.githubusercontent.com/<usuario>/<repositorio>/main/data/high_diamond_ranked_10min.csv"
```

Depois de exportar o modelo no Colab, copie `model.pkl` e `model.pkl.sha256` para
`api/models/` e rode `pytest` antes de subir: se o modelo novo não atingir os
requisitos, os testes de desempenho falham.
