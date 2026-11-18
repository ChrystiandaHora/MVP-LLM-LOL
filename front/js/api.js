/* Chamadas à API. No Docker o nginx encaminha /api para o back-end (mesma origem);
   aberto direto do disco (file://), fala com a API local na porta 5050. */
const Api = (() => {
  const BASE = window.location.protocol === "file:" ? "http://localhost:5050" : "/api";

  class ApiError extends Error {}

  async function request(path, options = {}) {
    let response;
    try {
      response = await fetch(`${BASE}${path}`, {
        headers: { "Content-Type": "application/json" },
        ...options,
      });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new ApiError("Não foi possível falar com a API. Ela está rodando?");
    }
    if (response.status === 422) throw new ApiError("Algum valor está fora do intervalo permitido.");
    if (!response.ok) throw new ApiError(`A API respondeu com erro (${response.status}).`);
    return response.status === 204 ? null : response.json();
  }

  return {
    ApiError,
    predict: (stats) => request("/predict", { method: "POST", body: JSON.stringify(stats) }),
    simulate: (stats, feature, signal) =>
      request("/simulate", { method: "POST", body: JSON.stringify({ stats, feature }), signal }),
    history: (limit = 20) => request(`/history?limit=${limit}`),
    clearHistory: () => request("/history", { method: "DELETE" }),
    model: () => request("/model"),
  };
})();
