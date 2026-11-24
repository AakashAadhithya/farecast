// Pipeline console: reads /api/v1/pipeline/status and /api/v1/model every 10 seconds.

(() => {
  const { request, cfg, money, escapeHtml, setOperatorKey, operatorKey } = FARECAST;
  const $ = (id) => document.getElementById(id);
  const REFRESH_MS = 10000;
  const num = (v, digits = 0) => (v === null || v === undefined ? "–" : Number(v).toLocaleString(undefined, {
    maximumFractionDigits: digits, minimumFractionDigits: digits,
  }));
  const pill = (status, text) => `<span class="status-pill s-${escapeHtml(status)}">${escapeHtml(text || status.replace("_", " "))}</span>`;
  const when = (iso) => (iso ? new Date(iso).toLocaleString() : "–");

  // ---------- pipeline graph ----------
  function layers(nodes, edges) {
    const depth = Object.fromEntries(nodes.map((n) => [n.id, 0]));
    for (let i = 0; i < nodes.length; i += 1) {
      for (const e of edges) depth[e.to] = Math.max(depth[e.to], depth[e.from] + 1);
    }
    return depth;
  }

  function renderDag(dag) {
    const { nodes, edges } = dag;
    if (!nodes.length) { $("dag").innerHTML = "<p>No dvc.yaml found.</p>"; return; }
    const depth = layers(nodes, edges);
    const cols = {};
    nodes.forEach((n) => { (cols[depth[n.id]] ||= []).push(n); });
    const W = 150, H = 70, GX = 46, GY = 26, PAD = 12;
    const maxRows = Math.max(...Object.values(cols).map((c) => c.length));
    const width = PAD * 2 + Object.keys(cols).length * (W + GX) - GX;
    const height = PAD * 2 + maxRows * (H + GY) - GY;
    const pos = {};
    Object.entries(cols).forEach(([c, list]) => {
      const offset = ((maxRows - list.length) * (H + GY)) / 2;
      list.forEach((n, r) => { pos[n.id] = { x: PAD + Number(c) * (W + GX), y: PAD + offset + r * (H + GY) }; });
    });
    const paths = edges.map((e) => {
      const a = pos[e.from], b = pos[e.to];
      const x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x - 6, y2 = b.y + H / 2, mx = (x1 + x2) / 2;
      return `<path class="edge" d="M${x1} ${y1} C${mx} ${y1} ${mx} ${y2} ${x2} ${y2}" marker-end="url(#arrow)"/>`;
    }).join("");
    const boxes = nodes.map((n) => {
      const p = pos[n.id];
      const meta = n.status === "never_run" ? "not run yet"
        : `${num(n.duration_s, 1)} s${n.throughput_rows_per_s ? ` · ${num(n.throughput_rows_per_s)} rows/s` : ""}`;
      const tip = n.error ? `${n.id} failed: ${n.error}` : `${n.id}: ${n.status}${n.last_run_at ? ` at ${when(n.last_run_at)}` : ""}`;
      return `<g class="node ${n.status}" transform="translate(${p.x},${p.y})">
          <title>${escapeHtml(tip)}</title>
          <rect width="${W}" height="${H}" rx="10"/>
          <circle class="dot ${n.status}" cx="16" cy="22" r="5"/>
          <text x="28" y="27" font-size="14.5" font-weight="700">${escapeHtml(n.id.replace("_", " "))}</text>
          <text class="meta" x="14" y="52">${escapeHtml(meta)}</text>
        </g>`;
    }).join("");
    $("dag").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Pipeline graph with ${nodes.length} stages">
        <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill="currentColor" style="color:var(--slate)"/></marker></defs>
        ${paths}${boxes}</svg>`;
    const failed = nodes.filter((n) => n.status === "failed").map((n) => n.id);
    $("dag-caption").textContent = failed.length
      ? `Stage ${failed.join(", ")} failed on its last run. Hover a box for the error.`
      : "Each box is a DVC stage; arrows show which outputs feed which stage. Hover a box for details.";
  }

  // ---------- model ----------
  function renderModel(model) {
    const m = model.test_metrics || {};
    const p = model.promotion || {};
    const live = model.live || {};
    const champ = model.champion;
    $("model").innerHTML = `
      <dl class="kv">
        <dt>Serving</dt><dd>${champ ? `version ${escapeHtml(champ.version)}` : pill("never_run", "no model yet")}</dd>
        <dt>Fallback</dt><dd>${model.previous ? `version ${escapeHtml(model.previous.version)}` : "none"}</dd>
        <dt>Fare error (test)</dt><dd>${m.fare ? `${money(m.fare.mae)} average` : "–"}</dd>
        <dt>Time error (test)</dt><dd>${m.duration ? `${num(m.duration.mae, 1)} min average` : "–"}</dd>
        <dt>Fare error (riders)</dt><dd>${live.fare_mae != null ? `${money(live.fare_mae)} over ${live.count} reports` : "no reports yet"}</dd>
        <dt>Last training</dt><dd>${p.decision ? `${pill(p.decision)} <span class="hint">${escapeHtml(p.reason || "")}</span>` : "–"}</dd>
      </dl>
      <div class="actions" style="margin-top:16px">
        <button class="btn btn-danger btn-small" id="rollback" type="button" ${model.previous ? "" : "disabled"}>
          Roll back to version ${model.previous ? escapeHtml(model.previous.version) : "–"}</button>
      </div>
      <div id="rollback-message" role="status"></div>`;
    $("rollback").addEventListener("click", rollback);
  }

  async function rollback() {
    if (!confirm("Serve the previous model version instead of the current one?")) return;
    try {
      const res = await request("/api/v1/model/rollback", { method: "POST", admin: true });
      $("rollback-message").innerHTML = `<div class="alert info">Rolled back. Version ${escapeHtml(res.champion)} will be serving within a minute.</div>`;
      refresh();
    } catch (err) {
      $("rollback-message").innerHTML = `<div class="alert">${escapeHtml(err.message)}</div>`;
    }
  }

  // ---------- drift ----------
  function renderDrift(drift, window) {
    if (!drift) { $("drift").innerHTML = "<p>No drift check yet. Run the pipeline to create one.</p>"; return; }
    const limit = drift.thresholds.psi;
    const scale = Math.max(limit * 2, ...Object.values(drift.feature_psi));
    const bars = Object.entries(drift.feature_psi).map(([f, v]) => `
      <div class="psi-row">
        <span>${escapeHtml(f.replaceAll("_", " "))}</span>
        <span class="psi-track" aria-hidden="true">
          <span class="psi-bar ${v > limit ? "over" : ""}" style="width:${Math.min(100, (v / scale) * 100)}%"></span>
          <span class="psi-limit" style="left:${(limit / scale) * 100}%"></span>
        </span>
        <span class="num">${num(v, 3)}</span>
      </div>`).join("");
    const perf = drift.performance || {};
    const reasons = drift.reasons.length
      ? `<ul>${drift.reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul>` : "";
    $("drift").innerHTML = `
      <p>${drift.drift_detected ? pill("drift", "Drift detected") : pill("ok", "No drift")}
        <span class="hint">${escapeHtml(drift.incoming_month)} compared with training months
        ${escapeHtml((window.train_months || [])[0] || "")} to ${escapeHtml((window.train_months || []).slice(-1)[0] || "")},
        checked ${when(drift.generated_at)}</span></p>
      ${reasons}
      <h3 style="margin-top:14px">Input shift (PSI, line = limit ${limit})</h3>
      ${bars}
      <dl class="kv" style="margin-top:14px">
        <dt>Fare distribution shift (KS)</dt><dd>${num(drift.target_ks.fare, 3)} (limit ${drift.thresholds.ks})</dd>
        <dt>Fare error on this month</dt><dd>${perf.fare ? `${money(perf.fare.incoming_mae)} vs ${money(perf.fare.test_mae)} at test` : "–"}</dd>
        <dt>Median fare</dt><dd>${drift.target_shift ? `${money(drift.target_shift.fare.incoming_median)} now, ${money(drift.target_shift.fare.train_median)} in training` : "–"}</dd>
      </dl>`;
  }

  // ---------- tables ----------
  function renderJobs(jobs) {
    if (!jobs.length) { $("jobs").innerHTML = "<p>No jobs yet. Start one from Run the pipeline.</p>"; return; }
    $("jobs").innerHTML = `<table><thead><tr><th>#</th><th>Job</th><th>Status</th><th>Started by</th><th>Result</th></tr></thead><tbody>
      ${jobs.map((j) => `<tr><td>${j.id}</td><td>${escapeHtml(j.job_type.replace("_", " "))}${j.payload && j.payload.month ? ` ${escapeHtml(j.payload.month)}` : ""}</td>
        <td>${pill(j.status)}</td><td>${escapeHtml(j.source)}</td><td>${escapeHtml(j.message || when(j.created_at))}</td></tr>`).join("")}
      </tbody></table>`;
  }

  function renderRuns(runs) {
    if (!runs.length) { $("runs").innerHTML = "<p>No stage has run yet. Run dvc repro or press Run pipeline.</p>"; return; }
    $("runs").innerHTML = `<table><thead><tr><th>Stage</th><th>Status</th><th>Finished</th><th class="num">Seconds</th>
      <th class="num">Rows in</th><th class="num">Rows/s</th><th>Run</th></tr></thead><tbody>
      ${runs.slice(0, 20).map((r) => `<tr><td>${escapeHtml(r.stage)}</td><td>${pill(r.status)}${r.error ? `<div class="hint" title="${escapeHtml(r.error)}">${escapeHtml(r.error.split("\n")[0].slice(0, 160))}</div>` : ""}</td>
        <td>${when(r.ended_at)}</td><td class="num">${num(r.duration_s, 1)}</td><td class="num">${num(r.rows_in)}</td>
        <td class="num">${num(r.throughput_rows_per_s)}</td><td>${escapeHtml(r.pipeline_run_id)}</td></tr>`).join("")}
      </tbody></table>`;
  }

  function renderQuality(dq) {
    if (!dq) { $("quality").innerHTML = "<p>No validation report yet.</p>"; return; }
    $("quality").innerHTML = `<table><thead><tr><th>Month</th><th class="num">Rows in</th><th class="num">Clean</th>
      <th class="num">Rejected</th><th>Top reason</th></tr></thead><tbody>
      ${Object.entries(dq.months).map(([m, r]) => {
        const top = Object.keys(r.rejected_by_rule || {})[0] || "–";
        return `<tr><td>${escapeHtml(m)}</td><td class="num">${num(r.rows_in)}</td><td class="num">${num(r.rows_out)}</td>
          <td class="num">${num(100 * r.reject_rate, 1)}%</td><td>${escapeHtml(top.replaceAll("_", " "))}</td></tr>`;
      }).join("")}</tbody></table>`;
  }

  function renderMonths(window) {
    const select = $("month");
    const current = select.value;
    select.innerHTML = (window.available_months || []).map((m) =>
      `<option value="${escapeHtml(m)}" ${m === window.incoming_month ? "selected" : ""}>${escapeHtml(m)}${m === window.incoming_month ? " (current)" : ""}</option>`).join("");
    if (current && [...select.options].some((o) => o.value === current)) select.value = current;
  }

  // ---------- actions ----------
  async function queue(body) {
    const msg = $("action-message");
    if (!operatorKey()) { msg.innerHTML = `<div class="alert">Enter the operator key first.</div>`; return; }
    try {
      const job = await request("/api/v1/pipeline/jobs", { method: "POST", body, admin: true });
      msg.innerHTML = `<div class="alert info">Job ${job.id} queued. The worker picks it up within a few seconds.</div>`;
      refresh();
    } catch (err) {
      msg.innerHTML = `<div class="alert">${escapeHtml(err.message)}</div>`;
    }
  }

  function renderTools() {
    const api = cfg.API_BASE_URL || "";
    const links = [
      ["MLflow experiments and models", cfg.MLFLOW_URL],
      ["Grafana dashboards", cfg.GRAFANA_URL ? `${cfg.GRAFANA_URL}/d/farecast-overview` : ""],
      ["Prometheus alerts", cfg.PROMETHEUS_URL ? `${cfg.PROMETHEUS_URL}/alerts` : ""],
      ["API reference", `${api}/docs`],
    ].filter(([, url]) => url);
    $("tool-links").innerHTML = links.map(([label, url]) =>
      `<a class="btn btn-quiet btn-small" href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(label)}</a>`).join("");
    $("toggle-grafana").hidden = !cfg.GRAFANA_URL;
  }

  async function refresh() {
    try {
      const [status, model] = await Promise.all([request("/api/v1/pipeline/status"), request("/api/v1/model")]);
      $("load-error").innerHTML = "";
      renderDag(status.dag);
      renderDrift(status.drift, status.window);
      renderModel(model);
      renderJobs(status.jobs || []);
      renderQuality(status.data_quality);
      renderMonths(status.window);
      const runs = await request("/api/v1/pipeline/runs?limit=20");
      renderRuns(runs);
    } catch (err) {
      $("load-error").innerHTML = `<div class="alert">${escapeHtml(err.message)}</div>`;
    }
  }

  $("key-form").addEventListener("submit", (e) => {
    e.preventDefault();
    setOperatorKey($("operator-key").value.trim());
    $("operator-key").value = "";
    $("action-message").innerHTML = `<div class="alert info">Key saved for this browser tab.</div>`;
  });
  $("run-pipeline").addEventListener("click", () => queue({ job_type: "run_pipeline" }));
  $("retrain").addEventListener("click", () => queue({ job_type: "retrain" }));
  $("ingest").addEventListener("click", () => queue({ job_type: "ingest_month", month: $("month").value }));
  $("toggle-grafana").addEventListener("click", (e) => {
    const section = $("grafana-section");
    const open = section.hidden;
    section.hidden = !open;
    e.target.setAttribute("aria-expanded", String(open));
    e.target.textContent = open ? "Hide live dashboard" : "Show live dashboard here";
    if (open && !$("grafana-frame").src) {
      $("grafana-frame").src = `${cfg.GRAFANA_URL}/d/farecast-overview?orgId=1&kiosk&refresh=10s`;
    }
  });

  renderTools();
  refresh();
  setInterval(refresh, REFRESH_MS);
})();
