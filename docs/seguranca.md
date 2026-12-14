# Boas práticas de software seguro aplicadas ao MVP

Reflexão pedida no item 6 do enunciado: como as práticas de Desenvolvimento de
Software Seguro se aplicam a este problema.

## Dados e anonimização

- O dataset é público (Kaggle, partidas ranqueadas Diamante) e não traz nome de
  invocador, conta ou região: já é **anonimizado na origem**.
- A única coluna identificadora, `gameId`, permitiria rastrear a partida na API da
  Riot e chegar aos jogadores. Ela é **descartada** em `ml/features.py`, pois não
  tem valor preditivo (**minimização de dados**).
- Se o projeto usasse dados coletados da API da Riot, o caminho seria:
  pseudonimizar o `puuid`/nome com hash e salt antes de salvar, nunca versionar a
  chave da API (usar variável de ambiente) e guardar só os agregados por time.
- O histórico guarda só o necessário: as 7 diferenças numéricas da partida, o
  resultado e a data. Não há nome, e-mail, IP ou qualquer identificador de quem
  fez a previsão. O simulador ao vivo não grava nada; só o botão "Registrar" grava.
- Os logs não registram os valores enviados, só o resultado da previsão.
- O banco é acessado pelo SQLAlchemy (consultas parametrizadas, sem SQL montado
  com texto do usuário) e o `limit` do histórico é validado (1 a 100).

## Integridade da cadeia de dados e do modelo

- O CSV foi baixado de três cópias públicas independentes e todas tinham o mesmo
  SHA-256 (`82b2e232…9ca6`), o que confirma que o arquivo não foi alterado.
- Carregar um `.pkl` executa código. Por isso `Predictor.load` só abre o modelo se
  o SHA-256 bater com `model.pkl.sha256` e **recusa** o arquivo se o hash faltar
  (falha fechada). A comparação usa `hmac.compare_digest`.
- O teste de desempenho (PyTest) é uma barreira: um modelo substituto que não
  atinja acurácia ≥ 0,70, F1 ≥ 0,70 e ganho ≥ 0,15 sobre o baseline não deve ir
  para produção.

## Validação de entrada

- Toda entrada passa pelo Pydantic (`api/schemas.py`) com tipo estrito, limites
  mínimo e máximo coerentes com o jogo e `extra="forbid"`: campos desconhecidos,
  textos ou valores impossíveis recebem 422 antes de chegar ao modelo.
- O front-end também valida (atributos `min`/`max`), mas o servidor nunca confia nele.
- O resultado é exibido com `textContent`, nunca `innerHTML`, o que evita XSS.

## Superfície de ataque e configuração

- Sem segredos no código. O único banco é o SQLite local do histórico, sem dados
  pessoais. Não há login: qualquer um que acesse a API pode ler ou apagar o
  histórico, o que só é aceitável porque o MVP roda localmente.
- O servidor roda com `debug=False` (o modo debug do Flask permite executar código remoto).
- O CORS é aberto (`*`) só para uso local; em produção, `ALLOWED_ORIGINS` deve
  listar apenas o domínio do front-end.
- As dependências têm versões fixas em `requirements.txt`.
- No Docker, a API roda com um usuário sem privilégios (não root), no gunicorn em
  vez do servidor de desenvolvimento do Flask, e a imagem final não leva os
  arquivos de teste nem o dataset. O PyTest vai instalado nela porque o projeto
  usa um único `requirements.txt`, mas não é executado.
- O build da imagem roda o PyTest: um modelo que não atinja os requisitos não gera
  imagem e, portanto, não é implantado.
- O nginx do front envia Content-Security-Policy (só fala com a própria origem e com
  a API), `X-Frame-Options: DENY` e `nosniff`; no compose o CORS da API aceita
  apenas `http://localhost:8080`.

## Riscos de uso do modelo

- O modelo acerta cerca de 73%: é uma estimativa, não uma certeza. A tela mostra
  a confiança da previsão para deixar isso claro.
- Ele não deve ser usado para apostas: o dataset cobre só o elo Diamante e uma
  versão antiga do jogo.
