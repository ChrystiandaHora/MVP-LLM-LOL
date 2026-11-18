/* Lógica da tela: simulador ao vivo, registro de previsões, abas. */
(() => {
  const FIELDS = ["gold_diff", "xp_diff", "kills_diff", "dragons_diff", "heralds_diff", "towers_diff", "first_blood"];
  const SLIDERS = ["gold_diff", "xp_diff", "kills_diff", "towers_diff"];
  const CURVE_UNITS = { gold_diff: "diferença de ouro", xp_diff: "diferença de experiência", kills_diff: "diferença de abates", towers_diff: "diferença de torres" };
  const EVEN_MATCH = { gold_diff: 0, xp_diff: 0, kills_diff: 0, dragons_diff: 0, heralds_diff: 0, towers_diff: 0, first_blood: 0 };
  const EXAMPLE = { gold_diff: 3200, xp_diff: 2500, kills_diff: 5, dragons_diff: 1, heralds_diff: 0, towers_diff: 1, first_blood: 1 };
  const DEBOUNCE_MS = 120;
  const STATUS_CLEAR_MS = 3000;
  const TIE_MARGIN = 0.02; // até 52/48 a partida é exibida como equilibrada

  const $ = (id) => document.getElementById(id);
  const form = $("form-partida");
  const curveSelect = $("curva-fator");
  const submitButton = form.querySelector("button[type=submit]");

  let pending = null;
  let debounceTimer = null;
  let statusTimer = null;
  let modelLoaded = false;

  /* ---------- Formulário ---------- */
  function readStats() {
    return Object.fromEntries(FIELDS.map((name) => {
      const field = form.elements[name];
      return [name, Number.parseInt(field.value, 10)];
    }));
  }

  function fillForm(stats) {
    FIELDS.forEach((name) => {
      const field = form.elements[name];
      if (field instanceof RadioNodeList) {
        field.value = String(stats[name]);
      } else {
        field.value = stats[name];
      }
    });
    SLIDERS.forEach(updateOutput);
  }

  function updateOutput(name) {
    const value = Number.parseInt(form.elements[name].value, 10);
    const output = $(`out-${name}`);
    output.textContent = value > 0 ? `+${value.toLocaleString("pt-BR")}` : value.toLocaleString("pt-BR");
    output.className = value > 0 ? "pos" : value < 0 ? "neg" : "";
  }

  function setStatus(message, kind = "") {
    clearTimeout(statusTimer);
    const status = $("status");
    status.textContent = message;
    status.className = `status ${kind}`.trim();
    if (kind === "ok") statusTimer = setTimeout(() => setStatus(""), STATUS_CLEAR_MS);
  }

  /* ---------- Simulador ao vivo ---------- */
  function renderPrediction(prediction) {
    const blue = prediction.blue_probability;
    $("pct-azul").textContent = `${Math.round(blue * 100)}%`;
    $("pct-vermelho").textContent = `${Math.round((1 - blue) * 100)}%`;
    $("cabo-azul").style.transform = `scaleX(${blue})`;
    const leader = Math.abs(blue - 0.5) < TIE_MARGIN ? "empate" : prediction.blue_wins ? "azul" : "vermelho";
    $("placar").dataset.lider = leader;
    $("veredito").textContent = leader === "empate" ? "Partida equilibrada" : `${prediction.winner} favorito`;
    Charts.renderContributions($("fatores"), prediction.contributions);
  }

  async function simulate() {
    if (pending) pending.abort();
    pending = new AbortController();
    const stats = readStats();
    const feature = curveSelect.value;
    try {
      const result = await Api.simulate(stats, feature, pending.signal);
      renderPrediction(result.prediction);
      Charts.renderCurve($("curva"), result.curve, stats[feature], CURVE_UNITS[feature]);
      if ($("status").classList.contains("erro")) setStatus("");
    } catch (error) {
      if (error.name !== "AbortError") setStatus(error.message, "erro");
    }
  }

  function scheduleSimulation() {
    clearTimeout(debounceTimer);
    debounceTimer = setTimeout(simulate, DEBOUNCE_MS);
  }

  async function registerPrediction(event) {
    event.preventDefault();
    submitButton.disabled = true;
    try {
      const prediction = await Api.predict(readStats());
      renderPrediction(prediction);
      setStatus(`Previsão registrada no histórico: ${prediction.winner} (${Math.round(prediction.probability * 100)}%).`, "ok");
    } catch (error) {
      setStatus(error.message, "erro");
    } finally {
      submitButton.disabled = false;
    }
  }

  /* ---------- Histórico e modelo ---------- */
  async function loadHistory() {
    try {
      const { entries } = await Api.history();
      Views.renderHistory($("historico-linhas"), $("historico-vazio"), entries);
    } catch (error) {
      setStatus(error.message, "erro");
    }
  }

  async function clearHistory() {
    if (!window.confirm("Apagar todas as previsões registradas?")) return;
    try {
      await Api.clearHistory();
      await loadHistory();
    } catch (error) {
      setStatus(error.message, "erro");
    }
  }

  async function loadModel() {
    if (modelLoaded) return;
    const container = $("modelo-conteudo");
    try {
      Views.renderModel(container, await Api.model());
      modelLoaded = true;
    } catch (error) {
      container.replaceChildren(Charts.el("p", "status erro", error.message));
    }
  }

  /* ---------- Abas ---------- */
  const tabs = [...document.querySelectorAll("[role=tab]")];
  const onShow = { "aba-historico": loadHistory, "aba-modelo": loadModel };

  function selectTab(tab) {
    tabs.forEach((t) => {
      const selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.tabIndex = selected ? 0 : -1;
      $(t.getAttribute("aria-controls")).hidden = !selected;
    });
    tab.focus();
    onShow[tab.id]?.();
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (step) selectTab(tabs[(index + step + tabs.length) % tabs.length]);
    });
  });

  /* ---------- Eventos ---------- */
  form.addEventListener("input", (event) => {
    if (SLIDERS.includes(event.target.name)) updateOutput(event.target.name);
    scheduleSimulation();
  });
  form.addEventListener("submit", registerPrediction);
  curveSelect.addEventListener("change", simulate);
  $("btn-exemplo").addEventListener("click", () => { fillForm(EXAMPLE); simulate(); });
  $("btn-zerar").addEventListener("click", () => { fillForm(EVEN_MATCH); simulate(); });
  $("btn-atualizar").addEventListener("click", loadHistory);
  $("btn-limpar").addEventListener("click", clearHistory);

  simulate();
})();
