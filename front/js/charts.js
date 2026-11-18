/* Gráficos desenhados com DOM/SVG puro (sem biblioteca e sem innerHTML). */
const Charts = (() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  function svgEl(tag, attrs = {}, text) {
    const el = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function signClass(value, epsilon = 0.0005) {
    if (value > epsilon) return "pos";
    if (value < -epsilon) return "neg";
    return "zero";
  }

  function formatPoints(impact) {
    const points = impact * 100;
    const sign = points > 0.05 ? "+" : "";
    return `${sign}${points.toFixed(1)}`;
  }

  /* Barras divergentes: azul para a direita, vermelho para a esquerda. */
  function renderContributions(container, contributions) {
    const maxAbs = Math.max(0.05, ...contributions.map((c) => Math.abs(c.impact)));
    const rows = [...contributions]
      .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
      .map((c) => {
        const kind = signClass(c.impact);
        const row = el("div", "fator");
        row.title = `${c.label}: ${formatPoints(c.impact)} pontos percentuais na chance do azul`;
        const track = el("div", "fator-trilho");
        const bar = el("div", `fator-barra ${kind === "neg" ? "neg" : "pos"}`);
        track.append(bar);
        row.append(el("span", "fator-nome", c.label), track, el("span", `fator-valor ${kind}`, `${formatPoints(c.impact)} pp`));
        requestAnimationFrame(() => { bar.style.transform = `scaleX(${Math.abs(c.impact) / maxAbs})`; });
        return row;
      });
    container.replaceChildren(...rows);
  }

  /* Curva da chance do azul conforme um fator, com marcador no valor atual. */
  function renderCurve(container, curve, currentValue, unitLabel) {
    const width = 560;
    const height = 240;
    const pad = { top: 16, right: 16, bottom: 34, left: 42 };
    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const { values, blue_probability: probs } = curve;
    const minX = values[0];
    const maxX = values[values.length - 1];
    const x = (v) => pad.left + ((v - minX) / (maxX - minX)) * innerW;
    const y = (p) => pad.top + (1 - p) * innerH;

    const svg = svgEl("svg", { viewBox: `0 0 ${width} ${height}` });

    [0, 0.25, 0.5, 0.75, 1].forEach((p) => {
      svg.append(svgEl("line", { x1: pad.left, x2: width - pad.right, y1: y(p), y2: y(p), class: p === 0.5 ? "meio" : "grade" }));
      svg.append(svgEl("text", { x: pad.left - 8, y: y(p) + 4, "text-anchor": "end" }, `${p * 100}%`));
    });
    [minX, (minX + maxX) / 2, maxX].forEach((v) => {
      svg.append(svgEl("text", { x: x(v), y: height - 12, "text-anchor": "middle" }, v.toLocaleString("pt-BR")));
    });
    svg.append(svgEl("text", { x: width - pad.right, y: height - 1, "text-anchor": "end" }, unitLabel));

    const points = values.map((v, i) => `${x(v)},${y(probs[i])}`);
    svg.append(svgEl("polygon", { points: `${x(minX)},${y(0)} ${points.join(" ")} ${x(maxX)},${y(0)}`, class: "area-azul" }));
    svg.append(svgEl("polyline", { points: points.join(" "), class: "linha" }));

    const clamped = Math.min(maxX, Math.max(minX, currentValue));
    const currentProb = interpolate(values, probs, clamped);
    svg.append(svgEl("line", { x1: x(clamped), x2: x(clamped), y1: pad.top, y2: y(0), class: "marcador-linha" }));
    svg.append(svgEl("circle", { cx: x(clamped), cy: y(currentProb), r: 6, class: "marcador" }));
    const anchor = x(clamped) > width - 90 ? "end" : "start";
    const offset = anchor === "end" ? -10 : 10;
    svg.append(svgEl("text", { x: x(clamped) + offset, y: y(currentProb) - 10, "text-anchor": anchor, class: "rotulo-marcador" },
      `${Math.round(currentProb * 100)}% azul`));

    container.replaceChildren(svg);
    container.setAttribute("aria-label",
      `Curva da chance do azul por ${unitLabel}: de ${Math.round(probs[0] * 100)}% em ${minX.toLocaleString("pt-BR")} ` +
      `até ${Math.round(probs[probs.length - 1] * 100)}% em ${maxX.toLocaleString("pt-BR")}. ` +
      `No valor atual (${currentValue.toLocaleString("pt-BR")}), ${Math.round(currentProb * 100)}%.`);
  }

  function interpolate(xs, ys, target) {
    for (let i = 1; i < xs.length; i += 1) {
      if (target <= xs[i]) {
        const t = (target - xs[i - 1]) / (xs[i] - xs[i - 1]);
        return ys[i - 1] + t * (ys[i] - ys[i - 1]);
      }
    }
    return ys[ys.length - 1];
  }

  return { el, renderContributions, renderCurve };
})();
