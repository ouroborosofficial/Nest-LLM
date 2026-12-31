"use strict";
/* Nest Monitor — Live Hardware, Speed, Context & Request Dashboard for Nest-LLM.
   Consumes the server's existing /api/state/stream SSE (zero extra engine overhead) and keeps
   60-second client-side ring buffers for CPU & System RAM alongside server-side GPU/speed history. */
(function () {
  const $ = id => document.getElementById(id);
  const isNum = v => typeof v === "number" && Number.isFinite(v);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);

  const fmtInt = n => isNum(n) ? Math.round(n).toLocaleString("en-US") : "—";
  const fmtDec = (n, d = 1) => isNum(n) ? n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "—";
  const fmtGiB = b => isNum(b) ? (b / 1073741824).toFixed(1) : "—";
  const fmtKt = n => {
    if (!isNum(n)) return "—";
    if (n >= 1048576) return `${(n / 1048576).toFixed(n >= 10485760 ? 0 : 1)}M`;
    if (n >= 10000) return `${Math.round(n / 1000)}k`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
    return String(Math.round(n));
  };
  const fmtCtx = n => {
    if (!isNum(n) || n <= 0) return "—";
    if (n >= 1048576) return `${+(n / 1048576).toFixed(1)}M`;
    return `${Math.round(n / 1024)}K`;
  };
  const fmtClock = tsSec => {
    if (!isNum(tsSec)) return "—";
    return new Date(tsSec * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  };
  const fmtShortClock = tsSec => {
    if (!isNum(tsSec)) return "—";
    return new Date(tsSec * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };
  const shortGpu = s => String(s || "").replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, "").trim();
  const shortCpu = s => String(s || "").replace(/\((R|TM)\)/gi, "").replace(/\s+\d+-Core Processor$/i, "").replace(/\s+Processor$/i, "").trim();

  const apiOrigin = () => window.BT_API_ORIGIN || "";
  const apiKey = () => {
    try { return sessionStorage.getItem("basalt.key") || ""; } catch (_) { return ""; }
  };
  const setApiKey = k => {
    try { sessionStorage.setItem("basalt.key", k); } catch (_) { /* ignore */ }
  };
  const authHeaders = extra => {
    const h = Object.assign({}, extra || {});
    const k = apiKey();
    if (k) h.Authorization = `Bearer ${k}`;
    return h;
  };

  /* ---- Rolling 60-sample local series for fields not stored in server history ---- */
  const MAX_HIST = 60;
  const localHist = { cpu: [], ram: [] };
  const pushHist = (arr, v) => {
    arr.push(isNum(v) ? v : null);
    if (arr.length > MAX_HIST) arr.shift();
  };

  let latestState = null;
  let sseController = null;
  let retryTimer = null;

  /* ---- Crisp SVG Sparkline Renderer ---- */
  function sparkSvg(series, opts) {
    const o = opts || {};
    const stroke = o.stroke || "var(--accent-bright)";
    const fill = o.fill || "var(--accent-fill)";
    const vals = (series || []).slice(-MAX_HIST);
    const nums = vals.filter(isNum);
    const w = 240, h = o.large ? 74 : 42, padTop = 6, padBot = 3;
    const minV = isNum(o.min) ? o.min : 0;
    const rawMax = nums.length ? Math.max(...nums) : 1;
    const maxV = isNum(o.max) ? Math.max(o.max, rawMax) : Math.max(rawMax * 1.12, o.floorMax || 1);
    const span = Math.max(1e-6, maxV - minV);
    const baseLine = `<line x1="0" y1="${h - padBot}" x2="${w}" y2="${h - padBot}" stroke="var(--line)" stroke-width="1"/>`;
    if (!nums.length) {
      return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">${baseLine}</svg>`;
    }
    const n = Math.max(vals.length, 2);
    const pts = [];
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (!isNum(v)) continue;
      const x = vals.length === 1 ? w : (i / (n - 1)) * w;
      const y = h - padBot - clamp((v - minV) / span, 0, 1) * (h - padTop - padBot);
      pts.push([x, y]);
    }
    if (!pts.length) {
      return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">${baseLine}</svg>`;
    }
    if (pts.length === 1) pts.unshift([0, pts[0][1]]);
    const dLine = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const dArea = `${dLine} L${pts[pts.length - 1][0].toFixed(1)},${h - padBot} L${pts[0][0].toFixed(1)},${h - padBot} Z`;
    return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">`
      + `${baseLine}<path d="${dArea}" fill="${fill}"/><path d="${dLine}" fill="none" stroke="${stroke}" stroke-width="1.75" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
  }

  /* ---- Context Fill Donut SVG ---- */
  function donutSvg(used, cap, cached, read, ans) {
    const r = 56, cx = 78, cy = 78, circ = 2 * Math.PI * r;
    const total = Math.max(1, cap || 1);
    const pct = cap > 0 ? Math.min(100, Math.round((used / cap) * 100)) : 0;
    const segs = [
      { v: Math.max(0, cached), c: "var(--accent-bright)" },
      { v: Math.max(0, read), c: "var(--accent)" },
      { v: Math.max(0, ans), c: "var(--ans)" },
    ];
    let offset = 0;
    const arcs = segs.map(s => {
      const frac = clamp(s.v / total, 0, 1);
      if (frac <= 0.001) return "";
      const len = frac * circ;
      const out = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${s.c}" stroke-width="13" `
        + `stroke-dasharray="${len.toFixed(2)} ${(circ - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}" `
        + `transform="rotate(-90 ${cx} ${cy})"/>`;
      offset += len;
      return out;
    }).join("");
    const sub = cap > 0 ? `${fmtKt(used)} / ${fmtKt(cap)}` : "—";
    return `<svg viewBox="0 0 156 156" role="img" aria-label="Context fill ${pct}%">`
      + `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--track)" stroke-width="13"/>`
      + arcs
      + `<text x="${cx}" y="${cy - 2}" text-anchor="middle" font-size="25" font-weight="700" fill="var(--fg)" font-family="Geist, sans-serif">${pct}%</text>`
      + `<text x="${cx}" y="${cy + 17}" text-anchor="middle" font-size="11" fill="var(--fg-3)" font-family="Geist Mono, monospace">${esc(sub)}</text>`
      + `</svg>`;
  }

  /* ---- Render Full Monitor Frame from SSE State ---- */
  function renderState(S) {
    latestState = S;
    const live = S.live || {};
    const eng = S.engine || {};
    const hw = S.hardware || {};
    const hs = S.hardware_static || {};
    const hist = S.history || {};
    const reqs = S.requests || [];
    const slots = S.slots || [];
    const totals = S.totals || {};
    const build = S.build || {};

    pushHist(localHist.cpu, hw.cpu);
    pushHist(localHist.ram, isNum(hw.ram_used) ? hw.ram_used / 1073741824 : null);

    // 1. Live Status Pill + Phase Progress
    const pill = $("nm-live-pill");
    const liveText = $("nm-live-text");
    const st = live.state || "idle";
    const maxCtx = eng.max_context || (slots[0] && slots[0].n_ctx) || 0;
    const slot0 = slots.find(x => x.is_processing) || slots[0] || {};
    const lastReq = reqs[0] || null;

    if (st === "generating") {
      pill.dataset.state = "generating";
      liveText.textContent = `Generating · ${fmtDec(live.tok_s, 1)} tok/s`;
    } else if (st === "reading") {
      pill.dataset.state = "reading";
      liveText.textContent = isNum(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0
        ? `Reading · ${fmtInt(live.prefill_tok_s_mean)} tok/s`
        : "Reading prompt…";
    } else if (st === "loading") {
      pill.dataset.state = "loading";
      const pct = live.load && isNum(live.load.percent) ? ` ${live.load.percent}%` : "";
      liveText.textContent = `Loading${pct}`;
    } else if (st === "asleep" || st === "unloaded") {
      pill.dataset.state = "idle";
      liveText.textContent = st === "asleep" ? "Asleep" : "Unloaded";
    } else {
      pill.dataset.state = "ready";
      liveText.textContent = "Ready · Idle";
    }

    const phaseMap = {
      generating: live.phase === "thinking" ? "Thinking" : "Generating",
      reading: "Reading prompt",
      loading: "Loading weights",
      asleep: "Asleep (VRAM yielded)",
      unloaded: "Unloaded (auto-loads on request)",
      idle: "Ready",
    };
    $("nm-phase").textContent = phaseMap[st] || st;

    const genTok = isNum(live.generated) ? live.generated : (slot0.generated || 0);
    const ctxUsed = isNum(slot0.ctx_used) ? slot0.ctx_used : ((live.kv && live.kv.used_tokens) || 0);
    if (st === "generating") {
      const denom = isNum(slot0.max_tokens) && slot0.max_tokens > 0 ? slot0.max_tokens : maxCtx;
      $("nm-phase-right").textContent = `${fmtInt(genTok)} / ${fmtInt(denom)} tokens · ${fmtDec(live.tok_s, 1)} tok/s`;
      const pct = denom > 0 ? clamp((genTok / denom) * 100, 3, 100) : 25;
      $("nm-progress-fill").style.width = `${pct.toFixed(1)}%`;
    } else if (st === "reading") {
      const pDone = isNum(slot0.prefill_done) ? slot0.prefill_done : 0;
      const pTot = live.prompt_tokens || slot0.prompt_tokens || 0;
      $("nm-phase-right").textContent = `${fmtInt(pDone)} / ${fmtInt(pTot)} prompt tokens`;
      $("nm-progress-fill").style.width = `${pTot > 0 ? clamp((pDone / pTot) * 100, 5, 100).toFixed(1) : 15}%`;
    } else if (st === "loading" && live.load && isNum(live.load.percent)) {
      $("nm-phase-right").textContent = `Loading weights · ${live.load.percent}%`;
      $("nm-progress-fill").style.width = `${clamp(live.load.percent, 2, 100)}%`;
    } else {
      $("nm-phase-right").textContent = maxCtx > 0
        ? `${fmtInt(ctxUsed)} / ${fmtInt(maxCtx)} ctx tokens`
        : "No active request";
      $("nm-progress-fill").style.width = maxCtx > 0 ? `${clamp((ctxUsed / maxCtx) * 100, 0, 100).toFixed(1)}%` : "0%";
    }

    // 2. Speed Card
    const decSeries = (hist.tok_s || []).map(v => (isNum(v) && v > 0 ? v : 0));
    const decBusy = (hist.tok_s || []).filter(v => isNum(v) && v > 0);
    const decNow = st === "generating" && isNum(live.tok_s) ? live.tok_s
      : (lastReq && isNum(lastReq.decode_tok_s) ? lastReq.decode_tok_s : (decBusy.length ? decBusy[decBusy.length - 1] : null));
    $("nm-dec-now").textContent = isNum(decNow) ? fmtDec(decNow, 1) : "—";
    const decRates = reqs.map(r => r.decode_tok_s).filter(v => isNum(v) && v > 0);
    const decPool = (decBusy.length ? decBusy : decRates).concat(isNum(decNow) && decNow > 0 ? [decNow] : []);
    $("nm-dec-minmax").textContent = decPool.length
      ? `min ${fmtDec(Math.min(...decPool), 1)} · max ${fmtDec(Math.max(...decPool), 1)}`
      : "min — · max —";
    $("nm-spark-dec").innerHTML = sparkSvg(decSeries, { large: true, floorMax: 20 });

    const MIN_READ = 512; // matches topbar.js: ignore tiny cached follow-ups whose fixed turn overhead skews tok/s
    const readNew = r => Math.max(0, (r.prompt_tokens || 0) - (r.reused || 0));
    const realPrefillRate = r => {
      const rd = readNew(r);
      return r.prompt_ms > 0 && rd >= MIN_READ ? rd / (r.prompt_ms / 1000) : null;
    };
    const preSeries = (hist.prefill_tok_s_mean || []).map(v => (isNum(v) && v > 0 ? v : 0));
    const reqPrefills = reqs.map(realPrefillRate).filter(v => isNum(v) && v > 0);
    const bestPre = S.best && S.best.prefill && isNum(S.best.prefill.tok_s) ? S.best.prefill.tok_s : null;
    const preBusy = (hist.prefill_tok_s_mean || []).filter(v => isNum(v) && v > 0);
    const preNow = st === "reading" && isNum(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0
      ? live.prefill_tok_s_mean
      : (reqPrefills.length ? reqPrefills[0] : (preBusy.length ? preBusy[preBusy.length - 1] : bestPre));
    $("nm-pre-now").textContent = isNum(preNow) ? fmtInt(preNow) : "—";
    const prePool = reqPrefills.length ? reqPrefills : (preBusy.length ? preBusy : (isNum(bestPre) ? [bestPre] : []));
    $("nm-pre-minmax").textContent = prePool.length
      ? `min ${fmtInt(Math.min(...prePool))} · max ${fmtInt(Math.max(...prePool))}`
      : "min — · max —";
    $("nm-spark-pre").innerHTML = sparkSvg(preSeries, { large: true, floorMax: 500 });

    // 3. Model Card
    const modelName = eng.model || "No model loaded";
    $("nm-model-name").textContent = modelName;
    $("nm-chat-model").textContent = `${modelName} · ${fmtCtx(maxCtx)} context`;
    const verStr = build.version ? `Nest-LLM v${build.version}` : "Nest-LLM";
    $("nm-model-sub").textContent = `${fmtCtx(maxCtx)} context · ${verStr}`;
    const verEl = $("nm-ver");
    if (verEl) {
      verEl.textContent = build.version ? `v${build.version}` : "";
      verEl.hidden = !build.version;
    }

    const decAvg = decRates.length ? decRates.reduce((a, b) => a + b, 0) / decRates.length : null;
    const preAvg = reqPrefills.length ? reqPrefills.reduce((a, b) => a + b, 0) / reqPrefills.length : null;
    $("nm-kv-dec").textContent = isNum(decAvg) ? `${fmtDec(decAvg, 1)} t/s` : "—";
    $("nm-kv-pre").textContent = isNum(preAvg) ? `${fmtInt(preAvg)} t/s` : "—";

    const reqCount = totals.requests || reqs.length || 0;
    const totIn = isNum(totals.prompt) ? totals.prompt
      : (isNum(totals.prompt_tokens) ? totals.prompt_tokens : reqs.reduce((a, r) => a + (r.prompt_tokens || 0), 0));
    const totOut = isNum(totals.written) ? totals.written
      : (isNum(totals.output_tokens) ? totals.output_tokens : reqs.reduce((a, r) => a + (r.output_tokens || 0), 0));
    const totCache = isNum(totals.reused) ? totals.reused
      : (isNum(totals.cached_tokens) ? totals.cached_tokens : reqs.reduce((a, r) => a + (r.reused || 0), 0));
    $("nm-kv-req").textContent = reqCount > 0 ? `${fmtInt(totIn / reqCount)} in · ${fmtDec(totOut / reqCount, 1)} out` : "—";
    $("nm-kv-reuse").textContent = totIn > 0 ? `${Math.round((totCache / totIn) * 100)}%` : "0%";

    const gpu0 = (hw.gpus || [])[0] || {};
    const gpu0Static = (hs.gpus || [])[0] || {};
    const gpu0Hist = (hist.gpus || [])[0] || {};
    const expSlots = gpu0.expert_slots;
    const expBytes = gpu0.vram_parts && gpu0.vram_parts.experts;
    const spillPct = eng.spill && isNum(eng.spill.fraction) ? `${(eng.spill.fraction * 100).toFixed(1)}% spill` : "0% spill";
    $("nm-kv-exp").textContent = isNum(expSlots)
      ? `${fmtInt(expSlots)} cached · ${spillPct}`
      : (eng.expert_total ? `${fmtInt(eng.expert_total)} total` : "Dense / Resident");
    $("nm-kv-since").textContent = `${fmtShortClock(totals.since || S.started)} · ${fmtInt(reqCount)} request${reqCount === 1 ? "" : "s"}`;

    // 4. 4x2 Hardware Grid
    $("nm-gpu-util").textContent = isNum(gpu0.util) ? Math.round(gpu0.util) : "—";
    $("nm-gpu-name").textContent = shortGpu(gpu0Static.name) || "No GPU detected";
    $("nm-spark-gpu").innerHTML = sparkSvg(gpu0Hist.util || [], { min: 0, max: 100 });

    $("nm-vram-used").textContent = fmtGiB(gpu0.mem_used);
    $("nm-vram-tot").textContent = `/ ${fmtGiB(gpu0.mem_total)} GB`;
    $("nm-vram-sub").textContent = isNum(expSlots)
      ? `${fmtInt(expSlots)} experts cached`
      : (isNum(gpu0.mem_used) && isNum(gpu0.mem_total) ? `${Math.round((gpu0.mem_used / gpu0.mem_total) * 100)}% used` : "—");
    const vramHistGiB = (gpu0Hist.mem_used || []).map(v => (isNum(v) ? v / 1073741824 : null));
    $("nm-spark-vram").innerHTML = sparkSvg(vramHistGiB, { min: 0, max: isNum(gpu0.mem_total) ? gpu0.mem_total / 1073741824 : 16 });

    $("nm-temp-now").textContent = isNum(gpu0.temp) ? Math.round(gpu0.temp) : "—";
    const temps = (gpu0Hist.temp || []).filter(isNum);
    const tempAvg = temps.length ? temps.reduce((a, b) => a + b, 0) / temps.length : gpu0.temp;
    $("nm-temp-avg").textContent = isNum(tempAvg) ? `avg ${Math.round(tempAvg)} °C` : "avg —";
    $("nm-spark-temp").innerHTML = sparkSvg(gpu0Hist.temp || [], { min: 20, max: 95, stroke: "var(--warm)", fill: "var(--warm-fill)" });

    $("nm-pwr-now").textContent = isNum(gpu0.power) ? Math.round(gpu0.power) : "—";
    const pwrs = (gpu0Hist.power || []).filter(isNum);
    const pwrAvg = pwrs.length ? pwrs.reduce((a, b) => a + b, 0) / pwrs.length : gpu0.power;
    const pwrLim = isNum(gpu0.power_limit) ? `of ${Math.round(gpu0.power_limit)} W limit` : "";
    $("nm-pwr-sub").textContent = [pwrLim, isNum(pwrAvg) ? `avg ${Math.round(pwrAvg)} W` : ""].filter(Boolean).join(" · ") || "—";
    $("nm-spark-pwr").innerHTML = sparkSvg(gpu0Hist.power || [], { min: 0, max: isNum(gpu0.power_limit) ? gpu0.power_limit : 400 });

    const pGen = gpu0.pcie_gen_max || gpu0.pcie_gen;
    const pWid = gpu0.pcie_width;
    $("nm-pcie-gen").textContent = isNum(pGen) ? `Gen${pGen}` : "—";
    $("nm-pcie-lanes").textContent = isNum(pWid) ? `x${pWid}` : "";
    const rx = isNum(gpu0.pcie_rx_mb) ? gpu0.pcie_rx_mb : null;
    const tx = isNum(gpu0.pcie_tx_mb) ? gpu0.pcie_tx_mb : null;
    $("nm-pcie-sub").textContent = isNum(rx)
      ? `RX ${fmtInt(rx)} · TX ${fmtInt(tx || 0)} MB/s`
      : (isNum(gpu0.h2d_gbps) ? `H2D ${gpu0.h2d_gbps.toFixed(1)} GB/s` : "PCIe link");
    $("nm-spark-pcie").innerHTML = sparkSvg(gpu0Hist.pcie_rx_mb || [], { min: 0, floorMax: 100 });

    $("nm-cpu-now").textContent = isNum(hw.cpu) ? Math.round(hw.cpu) : "—";
    const coreTxt = [hs.cores ? `${hs.cores} cores` : "", hs.threads ? `${hs.threads} threads` : ""].filter(Boolean).join(" · ");
    $("nm-cpu-sub").textContent = coreTxt || shortCpu(hs.cpu_name) || "—";
    $("nm-spark-cpu").innerHTML = sparkSvg(localHist.cpu, { min: 0, max: 100 });

    $("nm-disk-now").textContent = isNum(hw.disk_read_mb) ? fmtDec(hw.disk_read_mb, 1) : "0.0";
    $("nm-spark-disk").innerHTML = sparkSvg(hw.disk_hist || [], { min: 0, floorMax: 10, stroke: "var(--blue)", fill: "var(--blue-fill)" });

    const ramUsedGiB = isNum(hw.ram_used) ? hw.ram_used / 1073741824 : null;
    const ramTotGiB = isNum(hw.ram_total) ? hw.ram_total / 1073741824 : null;
    const ramPct = isNum(ramUsedGiB) && isNum(ramTotGiB) && ramTotGiB > 0 ? Math.round((ramUsedGiB / ramTotGiB) * 100) : null;
    $("nm-ram-used").textContent = isNum(ramUsedGiB) ? ramUsedGiB.toFixed(1) : "—";
    $("nm-ram-tot").textContent = isNum(ramTotGiB) ? `/ ${Math.round(ramTotGiB)} GB` : "/ — GB";
    $("nm-ram-sub").textContent = isNum(ramPct) ? `${ramPct}% used` : "—";
    $("nm-spark-ram").innerHTML = sparkSvg(localHist.ram, { min: 0, max: isNum(ramTotGiB) ? ramTotGiB : 64 });

    // 5. Context Fill Card + Hardware Meters
    const sRef = slot0.is_processing ? slot0 : (lastReq ? {
      n_ctx: maxCtx,
      ctx_used: slot0.ctx_used || ((lastReq.prompt_tokens || 0) + (lastReq.output_tokens || 0)),
      prompt_tokens: lastReq.prompt_tokens || 0,
      reused: lastReq.reused || 0,
      generated: lastReq.output_tokens || 0,
    } : slot0);
    const nCtx = sRef.n_ctx || maxCtx || 0;
    const cPrompt = sRef.prompt_tokens || 0;
    const cCached = clamp(sRef.reused || 0, 0, cPrompt);
    const cRead = Math.max(0, cPrompt - cCached);
    const cAns = sRef.generated || 0;
    const cUsed = Math.min(nCtx || (cCached + cRead + cAns), sRef.ctx_used || (cCached + cRead + cAns));
    const cFree = Math.max(0, nCtx - cUsed);

    $("nm-donut").innerHTML = donutSvg(cUsed, nCtx, cCached, cRead, cAns);
    $("nm-ctx-cached").textContent = fmtKt(cCached);
    $("nm-ctx-read").textContent = fmtKt(cRead);
    $("nm-ctx-ans").textContent = fmtKt(cAns);
    $("nm-ctx-free").textContent = nCtx > 0 ? fmtKt(cFree) : "—";

    const expBarRow = $("nm-m-exp-val").closest(".nm-meter");
    const expLabel = expBarRow ? expBarRow.querySelector(".nm-meter-hd span:first-child") : null;
    if (isNum(expSlots)) {
      if (expLabel) expLabel.textContent = "Experts in VRAM";
      const expPct = isNum(expBytes) && isNum(gpu0.mem_total) && gpu0.mem_total > 0
        ? clamp((expBytes / gpu0.mem_total) * 100, 0, 100)
        : (eng.expert_total > 0 ? clamp((expSlots / eng.expert_total) * 100, 0, 100) : 0);
      $("nm-m-exp-val").textContent = `${fmtInt(expSlots)}${isNum(expBytes) ? ` · ${fmtGiB(expBytes)} GB` : ""}`;
      $("nm-m-exp-bar").style.width = `${expPct.toFixed(1)}%`;
    } else {
      if (expLabel) expLabel.textContent = "GPU VRAM";
      const vPct = isNum(gpu0.mem_used) && isNum(gpu0.mem_total) && gpu0.mem_total > 0
        ? clamp((gpu0.mem_used / gpu0.mem_total) * 100, 0, 100)
        : 0;
      $("nm-m-exp-val").textContent = isNum(gpu0.mem_used) && isNum(gpu0.mem_total)
        ? `${fmtGiB(gpu0.mem_used)} / ${fmtGiB(gpu0.mem_total)} GB`
        : "—";
      $("nm-m-exp-bar").style.width = `${vPct.toFixed(1)}%`;
    }

    $("nm-m-ram-val").textContent = isNum(ramUsedGiB) && isNum(ramTotGiB) ? `${ramUsedGiB.toFixed(1)} / ${Math.round(ramTotGiB)} GB` : "—";
    $("nm-m-ram-bar").style.width = `${isNum(ramPct) ? ramPct : 0}%`;

    const tempPct = isNum(gpu0.temp) ? clamp((gpu0.temp / 95) * 100, 0, 100) : 0;
    $("nm-m-temp-val").textContent = isNum(gpu0.temp) ? `${Math.round(gpu0.temp)} °C` : "—";
    $("nm-m-temp-bar").style.width = `${tempPct.toFixed(1)}%`;

    // 6. Recent Requests Table
    const rows = [];
    if (st === "generating" || st === "reading") {
      rows.push({
        time: Date.now() / 1000 - (live.elapsed_s || 0),
        status: st === "reading" ? "Reading" : "Live",
        statusCls: "live",
        prompt: live.prompt_tokens || slot0.prompt_tokens || 0,
        reused: slot0.reused || 0,
        out: live.generated || 0,
        prefill: isNum(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0 ? live.prefill_tok_s_mean : null,
        decode: isNum(live.tok_s) && live.tok_s > 0 ? live.tok_s : null,
        hit: slot0.hit && isNum(slot0.hit.vram) ? `${(slot0.hit.vram * 100).toFixed(1)}%` + (isNum(slot0.hit.bus) && slot0.hit.bus > 0 ? ` +${(slot0.hit.bus * 100).toFixed(1)}% PCIe` : "") : "—",
        dur: live.elapsed_s,
      });
    }
    for (const r of reqs.slice(0, 12)) {
      const rd = readNew(r);
      const pRate = realPrefillRate(r);
      const pTip = !isNum(pRate) && rd > 0 ? `${fmtInt(rd)} new tokens (cached follow-up)` : "";
      const err = r.finish === "error";
      rows.push({
        time: r.time,
        status: err ? "Error" : "Done",
        statusCls: err ? "err" : "",
        prompt: r.prompt_tokens,
        reused: r.reused || 0,
        out: r.output_tokens,
        prefill: pRate,
        prefillTip: pTip,
        decode: r.decode_tok_s,
        hit: isNum(r.hit_rate) ? `${(r.hit_rate * 100).toFixed(1)}%` : "—",
        dur: r.duration_s,
      });
    }
    const tbody = $("nm-req-body");
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="9" class="nm-empty">No requests recorded in this session yet.</td></tr>`;
    } else {
      tbody.innerHTML = rows.map(r => `<tr>`
        + `<td>${esc(fmtClock(r.time))}</td>`
        + `<td><span class="nm-st ${r.statusCls}"><i></i>${esc(r.status)}</span></td>`
        + `<td class="r">${fmtInt(r.prompt)}</td>`
        + `<td class="r">${fmtInt(r.reused)}</td>`
        + `<td class="r">${fmtInt(r.out)}</td>`
        + `<td class="r"${r.prefillTip ? ` title="${esc(r.prefillTip)}"` : ""}>${isNum(r.prefill) ? fmtInt(r.prefill) : "—"}</td>`
        + `<td class="r">${isNum(r.decode) ? fmtDec(r.decode, 1) : "—"}</td>`
        + `<td class="r">${esc(r.hit)}</td>`
        + `<td class="r">${isNum(r.dur) ? `${r.dur.toFixed(1)} s` : "—"}</td>`
        + `</tr>`).join("");
    }
    $("nm-req-summary").textContent = reqCount > 0
      ? `Since ${fmtShortClock(totals.since || S.started)} · ${fmtInt(reqCount)} request${reqCount === 1 ? "" : "s"} · `
        + `${fmtInt(totIn)} prompt tokens read${isNum(preAvg) ? ` at ${fmtInt(preAvg)} tok/s` : ""} (${fmtInt(totCache)} reused) · `
        + `${fmtInt(totOut)} written${isNum(decAvg) ? ` at ${fmtDec(decAvg, 1)} tok/s` : ""}`
      : "No completed requests yet in this session.";

    // 7. About Tab facts
    $("nm-ab-eng").textContent = verStr + (build.commit ? ` (${build.commit})` : "");
    $("nm-ab-model").textContent = modelName;
    $("nm-ab-ctx").textContent = maxCtx > 0 ? `${fmtInt(maxCtx)} tokens (${fmtCtx(maxCtx)})` : "—";
    $("nm-ab-gpu").textContent = gpu0Static.name ? `${gpu0Static.name} (${fmtGiB(gpu0.mem_total)} GB)` : "—";
    $("nm-ab-cuda").textContent = [hs.driver ? `Driver ${hs.driver}` : "", hs.cuda ? `CUDA ${hs.cuda}` : ""].filter(Boolean).join(" · ") || "—";
    $("nm-ab-cpu").textContent = [shortCpu(hs.cpu_name), isNum(ramTotGiB) ? `${Math.round(ramTotGiB)} GB RAM` : ""].filter(Boolean).join(" · ") || "—";
    $("nm-ab-api").textContent = `${apiOrigin() || location.origin + "/"}v1 (OpenAI + Anthropic)`;
  }

  /* ---- SSE Connection to /api/state/stream ---- */
  async function connectStream() {
    clearTimeout(retryTimer);
    if (sseController) sseController.abort();
    const own = sseController = new AbortController();
    try {
      const r = await fetch("api/state/stream", {
        signal: own.signal,
        cache: "no-store",
        headers: authHeaders(),
      });
      if (own.signal.aborted) return;
      if (r.status === 401) {
        $("nm-auth").hidden = false;
        $("nm-live-pill").dataset.state = "offline";
        $("nm-live-text").textContent = "Locked";
        return;
      }
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      $("nm-auth").hidden = true;
      const reader = r.body.getReader();
      const decoder = new TextDecoder();
      const parse = createLogParser(data => {
        if (data && typeof data === "object") renderState(data);
      });
      while (!own.signal.aborted) {
        const { value, done } = await reader.read();
        if (done) throw new Error("Stream closed");
        if (!own.signal.aborted) parse(decoder.decode(value, { stream: true }));
      }
    } catch (_) {
      if (own.signal.aborted) return;
      $("nm-live-pill").dataset.state = "offline";
      $("nm-live-text").textContent = "Reconnecting…";
      retryTimer = setTimeout(connectStream, 2000);
    }
  }

  /* ---- Branded High-Res PNG Snapshot Exporter ---- */
  function exportSnapshot() {
    const S = latestState;
    if (!S) return;
    const dark = document.documentElement.dataset.theme === "dark";
    const C = dark
      ? { bg: "#0E1110", card: "#151917", line: "#262E29", fg: "#F2F3F1", fg2: "#A7B0AA", fg3: "#747E78", em: "#49A870", warm: "#DDA446" }
      : { bg: "#F2F3F1", card: "#FAFAF8", line: "#E0E3DD", fg: "#181A18", fg2: "#4F5550", fg3: "#7A807B", em: "#254E35", warm: "#C78A18" };
    const W = 1200, H = 675, dpr = 2;
    const canvas = document.createElement("canvas");
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const g = canvas.getContext("2d");
    g.scale(dpr, dpr);

    g.fillStyle = C.bg;
    g.fillRect(0, 0, W, H);

    // Header
    g.fillStyle = C.fg;
    g.font = "700 24px Geist, sans-serif";
    g.fillText("Nest", 44, 52);
    g.fillStyle = C.fg3;
    g.font = "400 13px 'Geist Mono', monospace";
    g.fillText("LIVE MONITOR SNAPSHOT", 108, 50);
    g.textAlign = "right";
    g.fillText(new Date().toLocaleString(), W - 44, 50);
    g.textAlign = "left";

    g.strokeStyle = C.line;
    g.beginPath(); g.moveTo(44, 72); g.lineTo(W - 44, 72); g.stroke();

    // Model + Big Metrics
    const eng = S.engine || {}, hw = S.hardware || {}, hs = S.hardware_static || {};
    const gpu0 = (hw.gpus || [])[0] || {}, gName = shortGpu(((hs.gpus || [])[0] || {}).name) || "GPU";
    g.fillStyle = C.fg;
    g.font = "700 28px Geist, sans-serif";
    g.fillText(eng.model || "Nest-LLM", 44, 120);
    g.fillStyle = C.fg2;
    g.font = "400 14px 'Geist Mono', monospace";
    g.fillText(`${fmtCtx(eng.max_context)} ctx · ${gName} · ${$("nm-ram-used").textContent} ${$("nm-ram-tot").textContent} RAM`, 44, 146);

    const drawCard = (x, y, w, h, title, val, sub, color) => {
      g.fillStyle = C.card;
      g.strokeStyle = C.line;
      g.lineWidth = 1;
      g.beginPath(); g.roundRect(x, y, w, h, 10); g.fill(); g.stroke();
      g.fillStyle = C.fg2; g.font = "500 13px Geist, sans-serif"; g.fillText(title, x + 20, y + 30);
      g.fillStyle = color || C.fg; g.font = "700 34px Geist, sans-serif"; g.fillText(val, x + 20, y + 76);
      g.fillStyle = C.fg3; g.font = "400 12px 'Geist Mono', monospace"; g.fillText(sub, x + 20, y + 104);
    };

    drawCard(44, 178, 356, 132, "Decode speed", `${$("nm-dec-now").textContent} t/s`, $("nm-dec-minmax").textContent, C.em);
    drawCard(422, 178, 356, 132, "Prefill speed", `${$("nm-pre-now").textContent} t/s`, $("nm-pre-minmax").textContent, C.fg);
    drawCard(800, 178, 356, 132, "Experts in VRAM", $("nm-kv-exp").textContent.split(" · ")[0] || "—", $("nm-vram-used").textContent + " " + $("nm-vram-tot").textContent, C.em);

    drawCard(44, 332, 262, 126, "GPU load", `${$("nm-gpu-util").textContent}%`, gName, C.fg);
    drawCard(326, 332, 262, 126, "GPU temp", `${$("nm-temp-now").textContent}°C`, $("nm-temp-avg").textContent, C.warm);
    drawCard(608, 332, 262, 126, "Power", `${$("nm-pwr-now").textContent} W`, $("nm-pwr-sub").textContent, C.fg);
    drawCard(890, 332, 266, 126, "System RAM", `${$("nm-ram-used").textContent} ${$("nm-ram-tot").textContent}`, $("nm-ram-sub").textContent, C.fg);

    // Recent summary card
    g.fillStyle = C.card; g.strokeStyle = C.line;
    g.beginPath(); g.roundRect(44, 480, W - 88, 120, 10); g.fill(); g.stroke();
    g.fillStyle = C.fg2; g.font = "600 14px Geist, sans-serif"; g.fillText("Session summary", 64, 512);
    g.fillStyle = C.fg; g.font = "400 14px 'Geist Mono', monospace"; g.fillText($("nm-req-summary").textContent.slice(0, 96), 64, 546);
    g.fillStyle = C.fg3; g.font = "400 12px 'Geist Mono', monospace";
    g.fillText(`PCIe: ${$("nm-pcie-gen").textContent} ${$("nm-pcie-lanes").textContent} · CPU: ${$("nm-cpu-now").textContent}% (${$("nm-cpu-sub").textContent}) · Disk read: ${$("nm-disk-now").textContent} MB/s`, 64, 576);

    g.fillStyle = C.fg3; g.font = "400 12px 'Geist Mono', monospace";
    g.fillText("github.com/ouroborosofficial/Nest-LLM", 44, H - 26);

    const a = document.createElement("a");
    a.download = `nest-monitor-${Date.now()}.png`;
    a.href = canvas.toDataURL("image/png");
    a.click();
    const lbl = $("nm-share-label");
    const prev = lbl.textContent;
    lbl.textContent = "Snapshot saved";
    setTimeout(() => { lbl.textContent = prev; }, 1800);
  }

  /* ---- Built-in Streaming Chat Tab ---- */
  const chatHistory = [];
  let chatAbort = null;

  async function sendChat(text) {
    const log = $("nm-chat-log");
    const empty = log.querySelector(".nm-chat-empty");
    if (empty) empty.remove();

    chatHistory.push({ role: "user", content: text });
    const uDiv = document.createElement("div");
    uDiv.className = "nm-msg user";
    uDiv.textContent = text;
    log.appendChild(uDiv);

    const aDiv = document.createElement("div");
    aDiv.className = "nm-msg asst";
    const thinkDet = document.createElement("details");
    thinkDet.className = "nm-think";
    thinkDet.hidden = true;
    const thinkSum = document.createElement("summary");
    thinkSum.textContent = "Thinking";
    const thinkBody = document.createElement("div");
    thinkDet.appendChild(thinkSum);
    thinkDet.appendChild(thinkBody);
    const ansBody = document.createElement("div");
    const metaDiv = document.createElement("div");
    metaDiv.className = "nm-msg-meta";
    aDiv.appendChild(thinkDet);
    aDiv.appendChild(ansBody);
    aDiv.appendChild(metaDiv);
    log.appendChild(aDiv);
    log.scrollTop = log.scrollHeight;

    chatAbort = new AbortController();
    $("nm-chat-stop").hidden = false;
    $("nm-chat-send").disabled = true;
    const t0 = performance.now();
    let fullAns = "", fullThink = "", outTok = 0;

    try {
      const model = (latestState && latestState.engine && latestState.engine.model) || "local";
      const r = await fetch(`${apiOrigin()}v1/chat/completions`, {
        method: "POST",
        signal: chatAbort.signal,
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ model, messages: chatHistory, stream: true }),
      });
      if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() || "";
        for (const ln of lines) {
          if (!ln.startsWith("data:")) continue;
          const payload = ln.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          let j;
          try { j = JSON.parse(payload); } catch (_) { continue; }
          const delta = ((j.choices || [])[0] || {}).delta || {};
          if (delta.reasoning_content) {
            fullThink += delta.reasoning_content;
            thinkDet.hidden = false;
            thinkBody.textContent = fullThink;
          }
          if (delta.content) {
            fullAns += delta.content;
            ansBody.textContent = fullAns;
          }
          if (j.usage && isNum(j.usage.completion_tokens)) outTok = j.usage.completion_tokens;
          log.scrollTop = log.scrollHeight;
        }
      }
      const sec = (performance.now() - t0) / 1000;
      const tps = outTok > 0 && sec > 0 ? ` · ${(outTok / sec).toFixed(1)} tok/s` : "";
      metaDiv.textContent = `${sec.toFixed(1)} s${outTok ? ` · ${outTok} tokens` : ""}${tps}`;
      if (fullAns) chatHistory.push({ role: "assistant", content: fullAns });
    } catch (e) {
      if (e.name !== "AbortError") ansBody.textContent = fullAns || `Error: ${e.message}`;
    } finally {
      chatAbort = null;
      $("nm-chat-stop").hidden = true;
      $("nm-chat-send").disabled = false;
    }
  }

  /* ---- Local Control Actions (Unload / Load / Clear Cache) ---- */
  async function postControl(path, label) {
    const out = $("nm-ctrl-msg");
    out.textContent = `${label}…`;
    const model = latestState && latestState.engine && latestState.engine.model;
    try {
      const r = await fetch(path, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(model ? { model } : {}),
      });
      const txt = await r.text();
      if (!r.ok) throw new Error(txt || `HTTP ${r.status}`);
      out.textContent = `${label}: OK`;
    } catch (e) {
      out.textContent = `${label} failed: ${e.message}`;
    }
  }

  /* ---- Wire UI Events ---- */
  function setTab(tab, updateHash) {
    if (!["monitor", "chat", "about"].includes(tab)) tab = "monitor";
    document.querySelectorAll("button.nm-tab[data-tab]").forEach(b => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("active", on);
      if (on) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
    });
    ["monitor", "chat", "about"].forEach(id => { $(`tab-${id}`).hidden = id !== tab; });
    document.title = `Nest — ${tab.charAt(0).toUpperCase() + tab.slice(1)}`;
    if (updateHash) {
      const target = tab === "monitor" ? location.pathname + location.search : `#${tab}`;
      try { history.replaceState(null, "", target); } catch (_) { /* ignore */ }
    }
  }
  document.querySelectorAll("button.nm-tab[data-tab]").forEach(btn => {
    btn.addEventListener("click", () => setTab(btn.dataset.tab, true));
  });
  const tabFromHash = () => {
    const h = (location.hash || "").replace(/^#/, "").toLowerCase();
    return ["monitor", "chat", "about"].includes(h) ? h : "monitor";
  };
  window.addEventListener("hashchange", () => setTab(tabFromHash(), false));
  if (location.hash) setTab(tabFromHash(), false);

  $("nm-theme-btn").addEventListener("click", () => {
    const cur = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = cur;
    try { localStorage.setItem("nest.monitor.theme", cur); } catch (_) { /* ignore */ }
  });

  $("nm-share-btn").addEventListener("click", exportSnapshot);

  $("nm-auth-form").addEventListener("submit", e => {
    e.preventDefault();
    const k = $("nm-auth-key").value.trim();
    if (!k) return;
    setApiKey(k);
    $("nm-auth-err").textContent = "";
    connectStream();
  });

  $("nm-chat-form").addEventListener("submit", e => {
    e.preventDefault();
    const inp = $("nm-chat-input");
    const txt = inp.value.trim();
    if (!txt || chatAbort) return;
    inp.value = "";
    sendChat(txt);
  });
  $("nm-chat-input").addEventListener("keydown", e => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("nm-chat-form").requestSubmit();
    }
  });
  $("nm-chat-stop").addEventListener("click", () => { if (chatAbort) chatAbort.abort(); });
  $("nm-chat-clear").addEventListener("click", () => {
    chatHistory.length = 0;
    $("nm-chat-log").innerHTML = `<div class="nm-chat-empty">Conversation cleared.</div>`;
  });

  $("nm-ctrl-unload").addEventListener("click", () => postControl("v1/unload", "Unload GPU"));
  $("nm-ctrl-load").addEventListener("click", () => postControl("v1/load", "Load Model"));
  $("nm-ctrl-cache").addEventListener("click", () => postControl("v1/cache/clear", "Clear KV Cache"));

  connectStream();
})();
