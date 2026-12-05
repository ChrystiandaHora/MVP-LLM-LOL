/* Renderização das abas Histórico e Sobre o modelo (sem innerHTML com dados). */
const Views = (() => {
  const { el } = Charts;
  const SIDE = { 1: "Azul", 0: "—", "-1": "Vermelho" };
  const FIRST_BLOOD = { 1: "Azul", 0.5: "—", 0: "Vermelho" };
  const ALGORITHM_NOTES = {
    SVM: "Máquina de vetores de suporte",
    KNN: "K vizinhos mais próximos",
    "Árvore": "Árvore de classificação",
    "Naive Bayes": "Naive Bayes gaussiano",
  };

  const pct = (value) => `${(value * 100).toFixed(1)}%`;
  const signed = (value) => (value > 0 ? `+${value.toLocaleString("pt-BR")}` : value.toLocaleString("pt-BR"));

  function renderHistory(tbody, emptyMessage, entries) {
    emptyMessage.hidden = entries.length > 0;
    const rows = entries.map((entry) => {
      const s = entry.stats;
      const when = new Date(entry.created_at).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
      const cells = [
        when, signed(s.gold_diff), signed(s.xp_diff), signed(s.kills_diff), signed(s.towers_diff),
        SIDE[s.dragons_diff], SIDE[s.heralds_diff], FIRST_BLOOD[s.first_blood],
      ].map((text) => el("td", "", text));
      const winner = el("td");
      winner.append(el("span", `badge ${entry.blue_wins ? "azul" : "vermelho"}`, entry.winner));
      const tr = el("tr");
      tr.append(...cells, winner, el("td", "", pct(entry.probability)));
      return tr;
    });
    tbody.replaceChildren(...rows);
  }

  function metric(label, value, extraClass = "") {
    const box = el("div", `metrica ${extraClass}`.trim());
    box.append(el("b", "", value), el("small", "", label));
    return box;
  }

  function highlightPanel(info) {
    const panel = el("section", "painel destaque");
    const params = el("div", "params");
    Object.entries(info.params).forEach(([key, value]) => params.append(el("span", "", `${key}: ${value}`)));
    const metrics = el("div", "metricas");
    metrics.append(
      metric("acurácia no teste", pct(info.test_metrics.accuracy)),
      metric("F1", info.test_metrics.f1.toFixed(3)),
      metric("precisão", pct(info.test_metrics.precision)),
      metric("recall", pct(info.test_metrics.recall)),
      metric("chute (classe majoritária)", pct(info.baseline_accuracy), "base"),
    );
    panel.append(
      el("h2", "", "Modelo em produção"),
      el("p", "algoritmo", info.algorithm),
      el("p", "dica", ALGORITHM_NOTES[info.algorithm] || ""),
      params,
      metrics,
    );
    return panel;
  }

  function confusionPanel(info) {
    const [[tn, fp], [fn, tp]] = info.confusion_matrix;
    const panel = el("section", "painel matriz");
    const table = el("table", "matriz-tabela");
    const head = el("tr");
    head.append(el("th"), el("th", "", "Previu vermelho"), el("th", "", "Previu azul"));
    const red = el("tr");
    red.append(el("th", "", "Venceu vermelho"), el("td", "acerto", tn), el("td", "erro", fp));
    const blue = el("tr");
    blue.append(el("th", "", "Venceu azul"), el("td", "erro", fn), el("td", "acerto", tp));
    table.append(head, red, blue);
    panel.append(
      el("h2", "", "Matriz de confusão"),
      el("p", "dica", `${info.n_test.toLocaleString("pt-BR")} partidas que o modelo nunca viu no treino.`),
      table,
    );
    return panel;
  }

  function comparisonPanel(info) {
    const panel = el("section", "painel");
    const list = el("div", "comparacao");
    const scores = info.comparison.map((row) => row.cv_accuracy);
    const floor = Math.min(...scores) - 0.01;
    const ceil = Math.max(...scores);
    [...info.comparison]
      .sort((a, b) => b.cv_accuracy - a.cv_accuracy)
      .forEach((row) => {
        const line = el("div", `comp-linha${row.algorithm === info.algorithm ? " melhor" : ""}`);
        line.title = Object.entries(row.params).map(([k, v]) => `${k}=${v}`).join(", ");
        const track = el("div", "comp-trilho");
        const bar = el("div", "comp-barra");
        bar.style.transform = `scaleX(${(row.cv_accuracy - floor) / (ceil - floor)})`;
        track.append(bar);
        line.append(el("span", "comp-nome", row.algorithm), track, el("span", "comp-valor", pct(row.cv_accuracy)));
        list.append(line);
      });
    panel.append(
      el("h2", "", "Comparação dos algoritmos"),
      el("p", "dica", `Acurácia média na validação cruzada (${info.cv_folds} folds), após otimizar os hiperparâmetros. Passe o mouse para ver a configuração.`),
      list,
    );
    return panel;
  }

  function datasetPanel(info) {
    const panel = el("section", "painel");
    const trained = new Date(info.trained_at).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
    panel.append(
      el("h2", "", "Dados e limites"),
      el("p", "dica",
        `Treinado com ${info.n_train.toLocaleString("pt-BR")} partidas ranqueadas Diamante em ${trained} ` +
        `(scikit-learn ${info.sklearn_version}). Fatores usados: ouro, experiência, abates, dragão, arauto, torres e primeiro abate.`),
      el("p", "nota",
        "Por que não passa de ~73%? Aos 10 minutos ainda falta a maior parte da partida: viradas, lutas tardias e decisões " +
        "que nenhum dado do início consegue antecipar. O modelo mede tendência, não certeza."),
    );
    return panel;
  }

  function renderModel(container, info) {
    container.replaceChildren(highlightPanel(info), confusionPanel(info), comparisonPanel(info), datasetPanel(info));
  }

  return { renderHistory, renderModel };
})();
