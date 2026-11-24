// Trip estimator page: zone pickers, input validation, the meter readout and feedback.

(() => {
  const { request, money, minutes, escapeHtml } = FARECAST;
  const $ = (id) => document.getElementById(id);
  const zonesByLabel = new Map();
  let passengers = 1;

  const zoneLabel = (z) => `${z.name} (${z.borough})`;

  async function loadZones() {
    try {
      const zones = await request("/api/v1/zones");
      const list = $("zone-list");
      list.innerHTML = "";
      for (const z of zones) {
        zonesByLabel.set(zoneLabel(z).toLowerCase(), z);
        const opt = document.createElement("option");
        opt.value = zoneLabel(z);
        list.appendChild(opt);
      }
    } catch (err) {
      showFormMessage(`Areas could not be loaded. ${err.message}`);
    }
  }

  function findZone(text) {
    const key = text.trim().toLowerCase();
    if (zonesByLabel.has(key)) return zonesByLabel.get(key);
    // Accept a unique partial match, e.g. "jfk" -> "JFK Airport (Queens)".
    const matches = [...zonesByLabel.entries()].filter(([label]) => label.includes(key));
    return key && matches.length === 1 ? matches[0][1] : null;
  }

  function setNow() {
    const d = new Date(Date.now() + 5 * 60000);
    d.setMinutes(Math.ceil(d.getMinutes() / 5) * 5, 0, 0);
    const pad = (n) => String(n).padStart(2, "0");
    $("date").value = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
    $("time").value = `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  }

  function setPassengers(n) {
    passengers = Math.min(6, Math.max(1, n));
    $("pax").textContent = passengers;
    $("pax-minus").disabled = passengers === 1;
    $("pax-plus").disabled = passengers === 6;
  }

  function fieldError(input, message) {
    input.setAttribute("aria-invalid", message ? "true" : "false");
    $(`${input.id}-error`).textContent = message || "";
  }

  function showFormMessage(text, kind = "") {
    $("form-message").innerHTML = text ? `<div class="alert ${kind}">${escapeHtml(text)}</div>` : "";
  }

  function validate() {
    const pickup = findZone($("pickup").value);
    const dropoff = findZone($("dropoff").value);
    fieldError($("pickup"), pickup ? "" : "Choose a pickup area from the list.");
    fieldError($("dropoff"), dropoff ? "" : "Choose a drop-off area from the list.");
    if (pickup) $("pickup").value = zoneLabel(pickup);
    if (dropoff) $("dropoff").value = zoneLabel(dropoff);
    if (!$("date").value || !$("time").value) {
      showFormMessage("Choose a pickup date and time, or press Now.");
      return null;
    }
    return pickup && dropoff ? { pickup, dropoff } : null;
  }

  function renderFactors(result) {
    const factors = result.explanation || [];
    if (!factors.length) return "";
    const maxAbs = Math.max(...factors.map((f) => Math.abs(f.impact)), 1);
    const rows = factors.map((f) => {
      const width = (Math.abs(f.impact) / maxAbs) * 100;
      const sign = f.impact >= 0 ? "+" : "−";
      return `<div class="factor">
          <span>${escapeHtml(f.factor)}</span>
          <span class="bar-track" aria-hidden="true"><span class="bar ${f.impact < 0 ? "neg" : ""}" style="left:0;width:${width}%"></span></span>
          <span class="amt">${sign}${money(Math.abs(f.impact))}</span>
        </div>`;
    }).join("");
    return `<div class="why">
        <h3>Why this price</h3>
        <p>A typical trip starts from about ${money(result.fare_baseline)}. These parts of your trip move it up or down:</p>
        ${rows}
      </div>`;
  }

  function renderResult(result) {
    $("meter").innerHTML = `
      <h2 class="visually-hidden" id="meter-title">Your estimate</h2>
      <p class="route-line"><b>${escapeHtml(result.pickup_zone)}</b> to <b>${escapeHtml(result.dropoff_zone)}</b></p>
      <div class="readout reveal">
        <div class="cell">
          <div class="name">Fare before tip</div>
          <div class="digits">${money(result.fare.estimate)}</div>
          <div class="range">Usually ${money(result.fare.low)} to ${money(result.fare.high)}</div>
        </div>
        <div class="cell">
          <div class="name">Trip time</div>
          <div class="digits time">${Math.round(result.duration.estimate)}<span class="unit">min</span></div>
          <div class="range">Usually ${minutes(result.duration.low)} to ${minutes(result.duration.high)}</div>
        </div>
      </div>
      ${renderFactors(result)}
      <div class="feedback">
        <form id="feedback-form" novalidate>
          <div class="field">
            <label for="actual-fare">Took this trip? Fare you paid, before tip ($)</label>
            <input id="actual-fare" type="number" inputmode="decimal" min="1" max="1000" step="0.01" placeholder="e.g. 27.50">
          </div>
          <button class="btn btn-quiet" type="submit">Send actual fare</button>
        </form>
        <div class="notice" id="feedback-message" role="status">Reporting the real fare helps FareCast notice when its estimates drift.</div>
      </div>`;
    $("feedback-form").addEventListener("submit", (e) => sendFeedback(e, result.prediction_id));
  }

  async function sendFeedback(event, predictionId) {
    event.preventDefault();
    const input = $("actual-fare");
    const value = Number(input.value);
    if (!input.value || !(value > 0) || value > 1000) {
      $("feedback-message").textContent = "Enter the fare you paid, between $1 and $1,000.";
      input.setAttribute("aria-invalid", "true");
      return;
    }
    input.setAttribute("aria-invalid", "false");
    try {
      const res = await request("/api/v1/feedback", { method: "POST", body: { prediction_id: predictionId, actual_fare: value } });
      $("feedback-message").textContent =
        `Saved. Our estimate was off by ${money(res.fare_error)} on this trip. Thank you.`;
      event.target.querySelector("button").disabled = true;
    } catch (err) {
      $("feedback-message").textContent = err.message;
    }
  }

  async function submit(event) {
    event.preventDefault();
    showFormMessage("");
    const zones = validate();
    if (!zones) return;
    const button = $("submit");
    button.disabled = true;
    button.textContent = "Estimating…";
    try {
      const result = await request("/api/v1/predict", {
        method: "POST",
        body: {
          pickup_zone_id: zones.pickup.id,
          dropoff_zone_id: zones.dropoff.id,
          pickup_datetime: `${$("date").value}T${$("time").value}:00`,
          passenger_count: passengers,
        },
      });
      renderResult(result);
    } catch (err) {
      showFormMessage(err.message);
    } finally {
      button.disabled = false;
      button.textContent = "Estimate fare";
    }
  }

  $("trip-form").addEventListener("submit", submit);
  $("now").addEventListener("click", setNow);
  $("swap").addEventListener("click", () => {
    const a = $("pickup").value;
    $("pickup").value = $("dropoff").value;
    $("dropoff").value = a;
  });
  $("pax-minus").addEventListener("click", () => setPassengers(passengers - 1));
  $("pax-plus").addEventListener("click", () => setPassengers(passengers + 1));
  for (const id of ["pickup", "dropoff"]) {
    $(id).addEventListener("change", () => fieldError($(id), ""));
  }
  setNow();
  setPassengers(1);
  loadZones();
})();
