// Thin REST client shared by all pages. The frontend talks to the backend ONLY through
// these calls, using the configurable base URL from config.js (loose coupling).

const FARECAST = (() => {
  const cfg = window.FARECAST_CONFIG || {};
  const base = (cfg.API_BASE_URL || "").replace(/\/$/, "");
  const KEY_STORAGE = "farecast.operatorKey";

  class ApiError extends Error {
    constructor(message, status, detail) {
      super(message);
      this.status = status;
      this.detail = detail;
    }
  }

  function operatorKey() {
    try { return sessionStorage.getItem(KEY_STORAGE) || ""; } catch { return ""; }
  }

  function setOperatorKey(value) {
    try { sessionStorage.setItem(KEY_STORAGE, value); } catch { /* private mode: key lasts for this page only */ }
  }

  async function request(path, { method = "GET", body, admin = false, timeoutMs = 15000 } = {}) {
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (admin) headers["X-API-Key"] = operatorKey();
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    let resp;
    try {
      resp = await fetch(`${base}${path}`, {
        method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal: controller.signal,
      });
    } catch (err) {
      const msg = err.name === "AbortError"
        ? "The service took too long to answer. Please try again."
        : "Can't reach the FareCast service. Check that it is running, then try again.";
      throw new ApiError(msg, 0, String(err));
    } finally {
      clearTimeout(timer);
    }
    if (resp.status === 204) return null;
    let data = null;
    try { data = await resp.json(); } catch { /* non-JSON error page */ }
    if (!resp.ok) {
      throw new ApiError((data && data.message) || `Request failed (${resp.status})`, resp.status, data && data.detail);
    }
    return data;
  }

  const money = (v) => `$${Number(v).toFixed(2)}`;
  const minutes = (v) => `${Math.round(Number(v))} min`;
  const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));

  return { cfg, request, ApiError, operatorKey, setOperatorKey, money, minutes, escapeHtml };
})();
