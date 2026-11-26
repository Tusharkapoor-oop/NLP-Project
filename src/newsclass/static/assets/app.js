/* ==========================================================================
   WIRE DESK — APPLICATION CONTROLLER
   --------------------------------------------------------------------------
   Drives the main NLP classification workspace (/): prediction requests,
   token attribution spotlighting, grounded reasoning, multi-tier comparison,
   feedback recording, and live telemetry charts. Zero external CDNs.
   ========================================================================== */

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const LABELS = ["World", "Sports", "Business", "Sci/Tech"];
  const TIER_ORDER = ["bronze", "silver", "gold"];
  const BULLETIN_KEY = "wire-desk.bulletin.v6";
  const MIX_COLORS = ["#e2c179", "#34d399", "#8fa6c8", "#d6986b"];

  const state = {
    tiers: [],
    labels: LABELS,
    last: null,
    filedText: "",
    bulletin: [],
    busy: false,
    defaultTier: null,
  };
  state.bulletin = loadBulletin();

  /* ---------------------------------------------------------------- utils */
  const esc = (value) =>
    String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  const pct = (value, decimals = 1) => `${(Number(value || 0) * 100).toFixed(decimals)}%`;
  const clock = (date = new Date()) =>
    `${date.toLocaleTimeString("en-GB", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    })} UTC`;
  const isEnter = (event) => event.key === "Enter" || event.code === "Enter";

  function loadBulletin() {
    try {
      const raw = localStorage.getItem(BULLETIN_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.filter((item) => item && item.text).slice(0, 20) : [];
    } catch {
      return [];
    }
  }

  function saveBulletin() {
    try {
      localStorage.setItem(BULLETIN_KEY, JSON.stringify(state.bulletin.slice(0, 20)));
    } catch {
      // Ignore private-browsing storage quota issues.
    }
  }

  function toast(message, kind = "ok") {
    const el = $("toast");
    if (!el) return;
    el.textContent = String(message).slice(0, 300);
    el.className = `toast is-visible ${kind === "error" ? "is-error" : ""}`;
    el.hidden = false;
    clearTimeout(toast._timer);
    toast._timer = setTimeout(() => {
      el.classList.remove("is-visible");
      setTimeout(() => {
        el.hidden = true;
      }, 260);
    }, 3600);
  }

  /* ------------------------------------------------------------------- API */
  const API = {
    async req(path, opts = {}) {
      const { timeout = 30_000, ...init } = opts;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeout);
      try {
        const response = await fetch(path, { cache: "no-store", signal: ctrl.signal, ...init });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) {
          throw new Error(String(data.detail || `HTTP ${response.status}`).slice(0, 240));
        }
        data.__reqId = response.headers.get("x-request-id") || data.__reqId || null;
        return data;
      } finally {
        clearTimeout(timer);
      }
    },
    get(path, timeout) {
      return this.req(path, { timeout });
    },
    post(path, body, timeout) {
      return this.req(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        timeout,
      });
    },
  };

  /* ------------------------------------------------------ subtle 3D scene */
  function initBackdrop() {
    if (REDUCED || !window.THREE) return;
    const canvas = $("bg-canvas");
    if (!canvas) return;
    try {
      const renderer = new window.THREE.WebGLRenderer({
        canvas,
        alpha: true,
        antialias: true,
        powerPreference: "low-power",
      });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));

      const scene = new window.THREE.Scene();
      const camera = new window.THREE.PerspectiveCamera(
        48,
        window.innerWidth / Math.max(1, window.innerHeight),
        0.1,
        100
      );
      camera.position.set(0, 1.4, 7.5);

      const geometry = new window.THREE.PlaneGeometry(24, 14, 28, 16);
      const material = new window.THREE.MeshBasicMaterial({
        color: 0xe2c179,
        wireframe: true,
        transparent: true,
        opacity: 0.055,
      });
      const mesh = new window.THREE.Mesh(geometry, material);
      mesh.rotation.x = -Math.PI * 0.36;
      mesh.position.y = -1.6;
      scene.add(mesh);

      const resize = () => {
        renderer.setSize(window.innerWidth, window.innerHeight);
        camera.aspect = window.innerWidth / Math.max(1, window.innerHeight);
        camera.updateProjectionMatrix();
      };
      resize();
      window.addEventListener("resize", resize, { passive: true });

      let raf = 0;
      const tick = (now) => {
        raf = requestAnimationFrame(tick);
        if (document.hidden) return;
        mesh.rotation.z = Math.sin(now * 0.00012) * 0.06;
        renderer.render(scene, camera);
      };
      raf = requestAnimationFrame(tick);
      window.addEventListener("pagehide", () => cancelAnimationFrame(raf), { once: true });
    } catch {
      // Headless or software contexts without WebGL fall back cleanly to CSS gradients.
    }
  }

  /* ---------------------------------------------------------------- clock */
  function startClock() {
    const el = $("mission-clock");
    if (!el) return;
    const tick = () => {
      el.textContent = clock();
      setTimeout(tick, 1000);
    };
    tick();
  }

  /* -------------------------------------------------------------- samples */
  function updateCount() {
    const copy = $("copy");
    const count = $("char-count");
    if (copy && count) {
      count.textContent = `${copy.value.length.toLocaleString()} chars`;
    }
  }

  function initSamples() {
    const SAMPLES = [
      ["The striker's late header sent his side through to the semi-final.", "Sports"],
      ["Shares fell sharply after the central bank raised interest rates again.", "Business"],
      ["Engineers released a patch for a flaw affecting millions of routers.", "Sci/Tech"],
      ["Envoys met for a third day of talks over the disputed border region.", "World"],
    ];
    const host = $("samples");
    if (!host) return;
    host.innerHTML = SAMPLES.map(
      ([text, label], index) =>
        `<button class="chip" type="button" data-sample="${index}" title="${esc(text)}">${esc(label)}</button>`
    ).join("");

    const applySample = (chip) => {
      const copy = $("copy");
      if (!chip || !copy) return;
      copy.value = SAMPLES[Number(chip.dataset.sample)][0];
      copy.focus();
      updateCount();
    };
    host.addEventListener("click", (event) => applySample(event.target.closest("[data-sample]")));
    host.addEventListener("keydown", (event) => {
      if (isEnter(event) || event.key === " ") {
        event.preventDefault();
        applySample(event.target.closest("[data-sample]"));
      }
    });
  }

  /* -------------------------------------------------------------- predict */
  function currentTier() {
    return document.querySelector('input[name="tier"]:checked')?.value || null;
  }

  function toggleLoading(show) {
    const empty = $("verdict-empty");
    const result = $("verdict-result");
    const loading = $("verdict-loading");
    if (show) {
      if (empty) empty.hidden = true;
      if (result) result.hidden = true;
      if (loading) loading.hidden = false;
    } else {
      if (loading) loading.hidden = true;
      if (result && state.last) result.hidden = false;
    }
  }

  async function fileStory() {
    const copy = $("copy");
    const btn = $("btn-file");
    if (!copy || state.busy) return;
    const text = copy.value.trim();
    if (!text) {
      toast("Paste a headline or article excerpt first.", "error");
      copy.focus();
      return;
    }

    state.busy = true;
    state.filedText = text;
    toggleLoading(true);
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Classifying…";
    }
    const hint = $("latency-hint");
    if (hint) hint.textContent = "Running model…";

    try {
      const payload = { text };
      const chosenTier = currentTier();
      if (chosenTier) payload.tier = chosenTier;
      const body = await API.post("/v1/explain", payload, 150_000);
      renderVerdict(body);
      addBulletin(text, body);
      pollInsights();
      runStatus();
      document.title = `${body.label || "Wire Desk"} · Wire Desk`;
      if (hint) hint.textContent = `${Math.round(body.latency_ms || 0)} ms (${body.tier})`;
    } catch (err) {
      toast(`Classification failed: ${err.message}`, "error");
      if (hint) hint.textContent = "Error";
      const empty = $("verdict-empty");
      if (!state.last && empty) empty.hidden = false;
    } finally {
      state.busy = false;
      toggleLoading(false);
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Classify";
      }
    }
  }

  function renderVerdict(body) {
    state.last = body;
    if (!REDUCED && window.Motion) {
      window.Motion.animate("#verdict-card", { opacity: [0.6, 1], y: [8, 0] }, { duration: 0.35 });
    }
    const empty = $("verdict-empty");
    if (empty) empty.hidden = true;
    const res = $("verdict-result");
    if (res) res.hidden = false;

    const label = $("verdict-label");
    if (label) {
      label.textContent = body.label || "—";
      label.classList.remove("is-filed");
      void label.offsetWidth;
      label.classList.add("is-filed");
    }

    const ref = body.__reqId ? body.__reqId.slice(0, 8) : Math.random().toString(16).slice(2, 10);
    if ($("verdict-ref")) $("verdict-ref").textContent = ref.toUpperCase();
    if ($("meta-tier")) $("meta-tier").textContent = body.tier;
    if ($("meta-latency")) $("meta-latency").textContent = `${Math.round(body.latency_ms || 0)} ms`;
    if ($("meta-version")) $("meta-version").textContent = `v${body.model_version || "2.2.0"}`;

    const conf = Number(body.confidence || 0);
    if ($("confidence-value")) $("confidence-value").textContent = pct(conf, 1);

    const rFg = document.querySelector(".conf-ring .r-fg");
    if (rFg) {
      const circ = 2 * Math.PI * 32;
      rFg.style.strokeDasharray = String(circ);
      rFg.style.strokeDashoffset = String(circ * (1 - conf));
      rFg.style.stroke =
        conf >= 0.8 ? "var(--gold)" : conf >= 0.55 ? "var(--silver)" : "var(--danger)";
    }

    renderBars(body.scores);
    renderExplain(body);
  }

  function renderBars(scores) {
    const host = $("bars");
    if (!host || !Array.isArray(scores)) return;
    const sorted = scores.slice().sort((a, b) => b.probability - a.probability);
    host.innerHTML = sorted
      .map((score, idx) => {
        const width = Math.max(1, score.probability * 100);
        return `
          <div class="bar-hit bar" role="listitem">
            <span class="b-label">${esc(score.label)}</span>
            <span class="b-track"><span class="b-fill ${idx === 0 ? "is-top" : ""}" style="width:${width.toFixed(1)}%"></span></span>
            <span class="b-pct">${pct(score.probability)}</span>
          </div>`;
      })
      .join("");

    if (!REDUCED && window.gsap) {
      window.gsap.from($$(".b-fill", host), {
        scaleX: 0,
        transformOrigin: "left center",
        duration: 0.55,
        ease: "power2.out",
        stagger: 0.04,
        clearProps: "transform",
      });
    }
  }

  function renderExplain(body) {
    const method = $("explain-method");
    const tokens = $("explain-tokens");
    if (!tokens) return;

    renderReasoning(body.reasoning);
    const list = Array.isArray(body.tokens) ? body.tokens : [];
    if (method) {
      method.textContent = list.length ? body.explanation_method || "linear contributions" : "no attribution";
    }
    if (!list.length) {
      tokens.innerHTML = `<span class="hint">${esc(body.explanation_context || "No token evidence returned.")}</span>`;
      return;
    }

    tokens.innerHTML = list
      .map((item) => {
        const neg = (item.contribution ?? 0) < 0;
        const val =
          item.contribution != null
            ? (item.contribution > 0 ? "+" : "") + item.contribution.toFixed(2)
            : `${((item.importance || 0) * 100).toFixed(0)}%`;
        return `<span class="token-pill evidence-pill ${neg ? "is-opp" : ""}" role="button" tabindex="0" title="Impact ${esc(val)} — click to trace" data-token="${esc(item.token)}">${esc(item.token)}<span>${esc(val)}</span></span>`;
      })
      .join("");
  }

  function renderReasoning(reasoning) {
    const root = $("reasoning");
    if (!root) return;
    if (!reasoning) {
      root.hidden = true;
      return;
    }
    root.hidden = false;
    if ($("reason-band")) $("reason-band").textContent = reasoning.confidence_band || "—";
    if ($("reason-summary")) $("reason-summary").textContent = reasoning.summary || "";

    const drivers = $("reason-drivers");
    if (drivers) {
      drivers.innerHTML = (reasoning.drivers || [])
        .map((driver, idx) => {
          const word = typeof driver === "string" ? driver : driver.word || driver.token || "";
          if (!word) return "";
          return `<span class="token-pill reason-driver" role="button" tabindex="0" title="Ranked driver #${idx + 1} — click to trace" data-token="${esc(word)}">${esc(word)}</span>`;
        })
        .join("");
    }

    const counter = $("reason-counter");
    if (counter) {
      const rows = Array.isArray(reasoning.perturbations) ? reasoning.perturbations : [];
      if (rows.length) {
        counter.innerHTML = rows
          .map((row) => {
            const after = row.confidence_after || 0;
            const width = Math.max(2, Math.min(100, after * 100));
            const sign = (row.delta || 0) > 0 ? "+" : "-";
            return `
              <div class="r-row reason-cf">
                <span class="token-pill" data-token="${esc(row.token)}">${esc(row.token)}</span>
                <span class="r-track"><span style="width:${width.toFixed(1)}%"></span></span>
                <span class="reason-cf-val">${(after * 100).toFixed(1)}% (${sign}${Math.abs((row.delta || 0) * 100).toFixed(1)} pts)</span>
              </div>`;
          })
          .join("");
      } else {
        const noteText = reasoning.alternative_label
          ? `Runner-up: ${reasoning.alternative_label} at ${((reasoning.alternative_confidence || 0) * 100).toFixed(1)}%.`
          : "Gradient token saliency is shown above.";
        counter.innerHTML = `<div class="r-row reason-cf is-empty"><span class="reason-cf-val">No counterfactual leave-one-out rows for this tier. ${esc(noteText)}</span></div>`;
      }
    }

    if ($("reason-caveat")) $("reason-caveat").textContent = reasoning.caveat || "";
  }

  /* ------------------------------------------------------------- feedback */
  function initFeedback() {
    const sel = $("feedback-label");
    if (!sel) return;
    sel.innerHTML =
      '<option value="">Select true topic…</option>' +
      LABELS.map((label) => `<option value="${esc(label)}">${esc(label)}</option>`).join("");
  }

  async function sendFeedback() {
    const sel = $("feedback-label");
    if (!sel) return;
    const corrected = sel.value;
    if (!corrected || !state.last) {
      toast("Select the correct topic label first.", "error");
      return;
    }
    try {
      await API.post("/v1/feedback", {
        request_id: state.last.__reqId || "",
        text: state.filedText,
        predicted_label: state.last.label,
        predicted_confidence: state.last.confidence || 0.5,
        corrected_label: corrected,
        tier: state.last.tier,
      });
      toast("Correction recorded for retraining feedback.", "ok");
    } catch (err) {
      toast(`Feedback failed: ${err.message}`, "error");
    }
  }

  /* -------------------------------------------------------------- compare */
  async function compareDesks() {
    const copy = $("copy");
    const activeText = state.filedText || (copy ? copy.value.trim() : "");
    if (!activeText || state.busy) {
      toast("Enter text to compare first.", "error");
      return;
    }
    state.filedText = activeText;
    const panel = $("compare-panel");
    const grid = $("compare-grid");
    const note = $("compare-note");
    if (!panel || !grid) return;

    const readyTiers = state.tiers.filter((t) => t.ready).map((t) => t.tier);
    const list = readyTiers.length ? readyTiers : TIER_ORDER;

    panel.hidden = false;
    grid.innerHTML = list
      .map(
        (tier) => `
      <div class="compare-cell compare-row" data-tier="${esc(tier)}">
        <div class="cc-name">${esc(tier)}</div>
        <div class="cc-label">Running…</div>
        <div class="cc-conf">Wait…</div>
      </div>`
      )
      .join("");
    if (note) note.textContent = `Querying ${list.length} active tier${list.length > 1 ? "s" : ""} independently…`;

    const settled = await Promise.allSettled(
      list.map((tier) => API.post("/v1/explain", { text: activeText, tier }, 150_000))
    );
    const out = list.map((tier, idx) => {
      const res = settled[idx];
      if (res.status === "rejected") return { tier, error: res.reason?.message || "Unavailable" };
      return {
        tier,
        served: res.value.tier,
        label: res.value.label,
        confidence: res.value.confidence,
        latency: res.value.latency_ms,
      };
    });

    grid.innerHTML = out
      .map((item) => {
        if (item.error) {
          return `
            <div class="compare-cell compare-row" data-tier="${esc(item.tier)}">
              <div class="cc-name">${esc(item.tier)}</div>
              <div class="cc-label" style="color:var(--danger)">Unavailable</div>
              <div class="cc-conf">${esc(item.error)}</div>
            </div>`;
        }
        const via = item.served && item.served !== item.tier ? ` · via ${esc(item.served)}` : "";
        return `
          <div class="compare-cell compare-row" data-tier="${esc(item.tier)}">
            <div class="cc-name">${esc(item.tier)}</div>
            <div class="cc-label">${esc(item.label)}</div>
            <div class="cc-conf">${pct(item.confidence)} · ${Math.round(item.latency || 0)} ms${via}</div>
          </div>`;
      })
      .join("");

    if (!REDUCED && window.gsap) {
      window.gsap.from($$(".compare-cell", grid), {
        y: 12,
        opacity: 0,
        duration: 0.35,
        stagger: 0.05,
        ease: "power2.out",
      });
    }

    const validLabels = out.filter((item) => item.label).map((item) => item.label);
    if (note) {
      if (validLabels.length <= 1) {
        note.textContent = validLabels.length ? `Single tier active (${validLabels[0]}).` : "Unavailable.";
      } else if (new Set(validLabels).size === 1) {
        note.textContent = `All ${validLabels.length} tiers agree on ${validLabels[0]}.`;
      } else {
        note.textContent = "Tiers diverge — compare token evidence.";
      }
    }
  }

  /* ------------------------------------------------------------- bulletin */
  function addBulletin(text, body) {
    if (!body) return;
    state.bulletin.unshift({
      text: text.slice(0, 300),
      label: body.label,
      confidence: body.confidence,
      tier: body.tier,
      at: Date.now(),
    });
    if (state.bulletin.length > 20) state.bulletin.pop();
    saveBulletin();
    renderBulletin();
  }

  function renderBulletin() {
    const tbody = $("bulletin-body");
    const empty = $("bulletin-empty");
    const count = $("bulletin-count");
    if (empty) empty.hidden = state.bulletin.length > 0;
    if (count) count.textContent = `${state.bulletin.length} filed`;
    if (!tbody) return;
    tbody.innerHTML = state.bulletin
      .map((entry) => {
        const snip = entry.text.length > 64 ? `${entry.text.slice(0, 64).trim()}…` : entry.text;
        return `
          <tr>
            <td class="mono">${esc(clock(new Date(entry.at)))}</td>
            <td class="mono" style="text-transform:uppercase">${esc(entry.tier)}</td>
            <td class="log-label">${esc(entry.label)}</td>
            <td class="mono">${pct(entry.confidence)}</td>
            <td>${esc(snip)}</td>
          </tr>`;
      })
      .join("");
  }

  /* ---------------------------------------------------------------- tiers */
  async function loadTiers() {
    const grid = $("desks-grid");
    const caption = $("desks-caption");
    try {
      const tiers = await API.get("/v1/tiers");
      state.tiers = Array.isArray(tiers) ? tiers : [];
      if (!state.tiers.length) return;
      if (grid) {
        grid.innerHTML = state.tiers
          .map((tier) => {
            const acc = tier.accuracy == null ? "—" : pct(tier.accuracy);
            const f1 = tier.macro_f1 == null ? "—" : Number(tier.macro_f1).toFixed(4);
            const lat = tier.latency_ms_p50 == null ? "—" : `${Math.round(tier.latency_ms_p50)} ms`;
            const sz =
              tier.size_mb == null
                ? "—"
                : tier.size_mb < 1
                  ? `${Math.round(tier.size_mb * 1000)} KB`
                  : `${Number(tier.size_mb).toFixed(1)} MB`;
            return `
              <article class="agent-card desk-card ${tier.ready ? "is-active" : ""}" data-tier="${esc(tier.tier)}">
                <div class="agent-head">
                  <span class="agent-name">${esc(tier.tier)}</span>
                  <span class="agent-status ${tier.ready ? "ready" : "off"}">${tier.ready ? "Ready" : "Missing"}</span>
                </div>
                <span class="agent-model">${esc(tier.model_name)} · ${esc(tier.display_name || "")}</span>
                <p class="agent-desc">${esc(tier.description || "")}</p>
                <div class="agent-stats">
                  <div><span>Accuracy</span><span>${acc}</span></div>
                  <div><span>Macro-F1</span><span>${f1}</span></div>
                  <div><span>Latency p50</span><span>${lat}</span></div>
                  <div><span>Artifact Size</span><span>${sz}</span></div>
                </div>
              </article>`;
          })
          .join("");
      }
      if (caption) caption.textContent = `${state.tiers.filter((t) => t.ready).length} / ${state.tiers.length} ready`;
    } catch {
      if (caption) caption.textContent = "Registry unreachable";
    }
  }

  /* ------------------------------------------------------------- insights */
  async function pollInsights() {
    try {
      const r = await API.get("/v1/insights");
      const set = (id, val) => {
        const el = $(id);
        if (el) el.textContent = val;
      };
      const win = r.window || {};
      const events = win.recent_events ?? r.labels ?? 0;
      const conf = r.confidence || {};
      const meanConf = conf.mean ?? r.mean_confidence ?? 0;
      const lat = r.latency || {};
      const p50 = lat.p50_ms ?? r.latency_ms_p50 ?? 0;
      const p95 = lat.p95_ms ?? r.latency_ms_p95 ?? 0;
      const pctConf = meanConf <= 1 ? meanConf * 100 : meanConf;

      set("ins-events", `${events} events`);
      set("ins-p50", `${Math.round(p50)} ms`);
      set("ins-p95", `${Math.round(p95)} ms`);
      set("ins-mean", `${pctConf.toFixed(1)}% avg conf`);
      set("ins-conf", `${pctConf.toFixed(1)}%`);
      set("ins-low", `${Math.round((conf.low_confidence_share ?? 0) * 100)}%`);
      set("ins-fallback", String(r.fallbacks ?? r.fallback_count ?? 0));
      set("ins-updated", `Updated ${clock()}`);

      const mix =
        Array.isArray(r.label_mix) && r.label_mix.length
          ? Object.fromEntries(r.label_mix.map((x) => [x.label, x.count]))
          : r.label_counts || {};
      LABELS.forEach((label) => {
        const el = $(`mix-${label.toLowerCase().replace("/", "")}`);
        if (el) el.textContent = mix[label] || 0;
      });
      const rows =
        Array.isArray(r.label_mix) && r.label_mix.length
          ? r.label_mix
          : Object.entries(mix).map(([label, count]) => ({ label, count }));
      renderMix(rows, events);

      const series = Object.values(r.series_labels || {})[0] || r.recent_counts;
      const svg = $("sparkline");
      if (svg && Array.isArray(series) && series.length > 1) {
        const maxVal = Math.max(...series, 1);
        const pts = series
          .map(
            (v, i) =>
              `${(i * (600 / (series.length - 1))).toFixed(1)},${(112 - (v / maxVal) * 94).toFixed(1)}`
          )
          .join(" ");
        svg.innerHTML = `<polyline points="${pts}" fill="none" stroke="var(--gold)" stroke-width="2" stroke-linejoin="round" />`;
      }
    } catch {
      // Insights telemetry refresh is non-fatal when offline.
    }
  }

  function renderMix(rows, total) {
    const legend = $("mix-legend");
    if (legend) {
      legend.innerHTML = rows
        .map((row, idx) => {
          const share = row.share != null ? row.share : total ? row.count / total : 0;
          return `<li><span class="mix-dot" style="background:${MIX_COLORS[idx % MIX_COLORS.length]}"></span><span class="mix-name">${esc(row.label)}</span><b>${row.count}</b><em>${pct(share, 0)}</em></li>`;
        })
        .join("");
    }
    const segs = $("mix-segments");
    if (segs) {
      const circ = 2 * Math.PI * 54;
      let offset = 0;
      segs.innerHTML = rows
        .map((row, idx) => {
          const share = row.share != null ? row.share : total ? row.count / total : 0;
          const len = circ * Math.max(0, Math.min(1, share));
          const seg = `<circle cx="70" cy="70" r="54" fill="none" stroke="${MIX_COLORS[idx % MIX_COLORS.length]}" stroke-width="10" stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 70 70)" />`;
          offset += len;
          return seg;
        })
        .join("");
    }
  }

  /* --------------------------------------------------------------- status */
  async function runStatus() {
    const st = $("status-text");
    const sysStatus = $("sys-status");
    const sysTier = $("sys-tier");
    try {
      const r = await API.get("/readyz");
      state.defaultTier = r.default_tier || "gold";
      if (st) st.innerHTML = `<span class="led on-green"></span>Online · ${esc(state.defaultTier)}`;
      if (sysStatus) sysStatus.textContent = "online";
      if (sysTier) sysTier.textContent = state.defaultTier;
    } catch {
      if (st) st.innerHTML = '<span class="led on-red"></span>Offline';
      if (sysStatus) sysStatus.textContent = "offline";
    }
  }

  /* ------------------------------------------------------ token spotlight */
  function initTokenSpotlight() {
    const spotlightToken = (event) => {
      const pill = event.target.closest(".token-pill");
      if (!pill) return;
      if (event.type === "keydown") event.preventDefault();
      const target = pill.dataset.token || "";
      $$(".token-pill").forEach((node) => {
        node.classList.toggle("is-spotlit", (node.dataset.token || "") === target);
      });
    };
    document.body.addEventListener("click", spotlightToken);
    document.body.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") spotlightToken(event);
    });
  }

  /* --------------------------------------------------------- scroll & nav */
  function initMotion() {
    if (REDUCED || !window.gsap) return;
    if (window.ScrollTrigger) window.gsap.registerPlugin(window.ScrollTrigger);
    if (window.ScrollToPlugin) {
      window.gsap.registerPlugin(window.ScrollToPlugin);
      for (const link of $$('.nav-links a[href^="#"]')) {
        link.addEventListener("click", (event) => {
          const target = link.getAttribute("href");
          if (!target || target === "#") return;
          event.preventDefault();
          window.gsap.to(window, {
            duration: 0.55,
            scrollTo: { y: target, offsetY: 74 },
            ease: "power2.out",
          });
        });
      }
    }
  }

  /* ----------------------------------------------------------------- init */
  function init() {
    startClock();
    initSamples();
    initFeedback();
    initTokenSpotlight();
    initBackdrop();
    initMotion();

    const copy = $("copy");
    if (copy) {
      copy.addEventListener("input", updateCount);
      copy.addEventListener("keydown", (event) => {
        if ((event.ctrlKey || event.metaKey) && isEnter(event)) {
          event.preventDefault();
          fileStory();
        }
      });
    }
    updateCount();

    $("btn-file")?.addEventListener("click", fileStory);
    $("btn-compare")?.addEventListener("click", compareDesks);
    $("btn-feedback")?.addEventListener("click", sendFeedback);
    $("btn-clear")?.addEventListener("click", () => {
      if (!copy) return;
      copy.value = "";
      updateCount();
      state.last = null;
      state.filedText = "";
      document.title = "Wire Desk · NLP Classification Studio";
      if ($("verdict-empty")) $("verdict-empty").hidden = false;
      if ($("verdict-result")) $("verdict-result").hidden = true;
      if ($("compare-panel")) $("compare-panel").hidden = true;
      copy.focus();
    });
    $("btn-explain")?.addEventListener("click", () => {
      if (!state.last) {
        fileStory();
        return;
      }
      const panel = $("reasoning");
      const block = $("explain-panel");
      const target = panel && !panel.hidden ? panel : block;
      if (target) {
        target.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "center" });
        target.classList.remove("is-pulsed");
        void target.offsetWidth;
        target.classList.add("is-pulsed");
      }
    });

    loadTiers();
    runStatus();
    pollInsights();
    renderBulletin();
    setInterval(runStatus, 30_000);
    setInterval(pollInsights, 15_000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
