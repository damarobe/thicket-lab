/* THICKET Lab - core: API, jobs, Plotly theme, router, shared 3D scene rendering, overview */
(function () {
  'use strict';
  const T = window.THK;
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  T.$ = $; T.$$ = $$;

  // ------------------------------------------------------------------ API
  T.api = async function (path, body) {
    const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
    const r = await fetch(path, opt);
    if (!r.ok) { const t = await r.text(); throw new Error(`${r.status}: ${t.slice(0, 300)}`); }
    return r.json();
  };
  T.poll = function (jid, el, onProgress) {
    return new Promise((resolve, reject) => {
      const tick = async () => {
        try {
          const j = await T.api(`/api/jobs/${jid}?include_result=false`);
          if (el) T.jobUI(el, j);
          if (onProgress) onProgress(j);
          if (j.status === 'done') { const full = await T.api(`/api/jobs/${jid}`); resolve(full.result); }
          else if (j.status === 'error') reject(new Error(j.error));
          else setTimeout(tick, 700);
        } catch (e) { reject(e); }
      };
      tick();
    });
  };
  T.jobUI = function (el, j) {
    const pct = Math.round((j.progress || 0) * 100);
    const el_s = j.elapsed ? `${j.elapsed.toFixed(0)} s` : '';
    el.innerHTML = `<div>${j.status === 'done' ? '✓ done' : j.status === 'error' ? '✗ error' : 'running'} · ${j.stage || ''} <span style="float:right" class="mono">${pct}% ${el_s}</span></div><div class="progress"><div style="width:${pct}%"></div></div>`;
  };
  T.toast = function (msg, err) {
    const t = $('#toast'); t.textContent = msg; t.className = 'toast on' + (err ? ' err' : '');
    clearTimeout(T._tt); T._tt = setTimeout(() => t.className = 'toast', err ? 7000 : 3500);
  };

  // ------------------------------------------------------------ formatting
  T.f = (v, d = 3) => (v === null || v === undefined || Number.isNaN(v)) ? '—' : (+v).toFixed(d);
  T.pct = (v, d = 1) => (v === null || v === undefined) ? '—' : (100 * v).toFixed(d) + '%';
  T.showPaper = () => $('#show-paper').checked;

  // ---------------------------------------------------------- Plotly theme
  const AX = { gridcolor: '#1b2b27', zerolinecolor: '#2a423b', linecolor: '#2a423b', tickfont: { size: 10.5 }, title: { font: { size: 11.5 } } };
  function merge(a, b) {
    const o = Array.isArray(a) ? [...a] : { ...a };
    for (const k in b) o[k] = (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a && typeof a[k] === 'object') ? merge(a[k], b[k]) : b[k];
    return o;
  }
  T.merge = merge;
  T.AX = AX;
  T.layout = (extra = {}) => JSON.parse(JSON.stringify(merge({
    paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, sans-serif', color: '#cfe3db', size: 11 },
    margin: { l: 52, r: 16, t: 12, b: 42 }, xaxis: AX, yaxis: AX,
    legend: { orientation: 'h', y: 1.14, x: 0, font: { size: 10.5 }, bgcolor: 'rgba(0,0,0,0)' },
    hoverlabel: { bgcolor: '#13211d', bordercolor: '#2a423b', font: { family: 'JetBrains Mono', size: 11 } },
  }, extra)));
  T.plot = (id, data, lay = {}, cfg = {}) => {
    const el = typeof id === 'string' ? document.getElementById(id) : id;
    if (!el || !window.Plotly) return;
    Plotly.react(el, data, T.layout(lay), Object.assign({ displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines'] }, cfg));
  };
  T.C = {
    sevae: '#8aa39a', enh2026: '#b48cff', lidar_occ: '#f5b041', thicket_passive: '#5ab0ff', thicket: '#3ddc97', field: '#ff6b8a',
    rgb: '#8aa39a', semdepth: '#b48cff', topo: '#f5b041', det: '#5ab0ff',
    accent: '#3ddc97', blue: '#5ab0ff', amber: '#f5b041', rose: '#ff6b8a', violet: '#b48cff', gray: '#8aa39a', paper: '#e6f1ec'
  };

  // ------------------------------------------------------- slider outputs
  T.bindOutputs = function () {
    $$('input[type=range]').forEach(r => {
      const o = document.getElementById('o-' + r.id);
      if (!o) return;
      const upd = () => { o.textContent = r.value; };
      r.addEventListener('input', upd); upd();
    });
  };

  // ----------------------------------------------------------------- router
  const TITLES = {
    overview: ['Overview', 'Topology-aware hidden-branch beliefs and counterfactual active perception for risk-constrained UAV navigation in dense forests'],
    belief: ['Forest Belief', 'Stages 1–3 · partially observable forest, multimodal sensing and the stochastic topology-aware branch-graph posterior'],
    active: ['Counterfactual Active Perception', 'Stage 5 · score short safe sensing maneuvers by how much they reduce collision-relevant entropy'],
    loc: ['Trunk-Anchored Localization', 'Stage 4 · sliding-window robust estimation with ambiguous-match rejection and clearance inflation'],
    nav: ['Closed-Loop Flight', 'Stage 6 · chance-constrained trajectory screening, independent safety supervisor, Algorithm 1'],
    train: ['Completion Decoder Training', 'PyTorch mixture-density ensemble trained by hiding known branch segments and asking for their completion'],
    rep: ['Replication', 'Re-run E1–E6 on the simulator and compare against the values reported in the manuscript'],
    runtime: ['Runtime', 'E7 · end-to-end latency, capture → command, per pipeline stage'],
  };
  T.onView = {};
  T.go = function (v) {
    $$('.nav-item').forEach(b => b.classList.toggle('active', b.dataset.view === v));
    $$('.view').forEach(s => s.classList.toggle('active', s.id === 'view-' + v));
    $('#page-title').textContent = TITLES[v][0]; $('#page-sub').textContent = TITLES[v][1];
    if (T.onView[v]) T.onView[v]();
    setTimeout(() => $$('#view-' + v + ' .js-plotly-plot').forEach(p => Plotly.Plots.resize(p)), 30);
  };
  $$('.nav-item').forEach(b => b.addEventListener('click', () => T.go(b.dataset.view)));
  $$('[data-goto]').forEach(b => b.addEventListener('click', () => T.go(b.dataset.goto)));

  // ----------------------------------------------------- shared 3D drawing
  T.sampleColor = (m, M, a = 0.9) => T.hsl((18 + m * 137.508) % 360, 0.85, 0.62, a);
  T.STATE_COL = [[0.33, 0.42, 0.40, 0.55], [1.0, 0.42, 0.54, 0.95], [0.96, 0.69, 0.25, 0.95], [0.24, 0.86, 0.59, 1]];

  /** Base forest: ground, trunks, foliage, ground-truth branch points (coloured by state or radius). */
  T.drawForest = function (V, S, opts = {}) {
    const cfg = S.cfg, L = cfg.length, W = cfg.width;
    const [gp, gc] = T.Geo.grid(-1, L + 1, -W / 2 - 1, W / 2 + 1, 1, [0.12, 0.2, 0.18, 1]);
    V.lines('grid', gp, gc);
    const [tp, tn, tc] = T.Geo.cylinders(S.trunks.map(t => [t[0], t[1], t[2], Math.min(t[3], 6.2)]), T.hex('#6d5038'));
    V.mesh('trunks', tp, tn, tc);
    const F = S.foliage, fp = new Float32Array(F.length * 3), fc = new Float32Array(F.length * 4), fs = new Float32Array(F.length);
    F.forEach((f, i) => { fp.set([f[0], f[1], f[2]], i * 3); fc.set([0.27, 0.6, 0.33, 0.2], i * 4); fs[i] = f[3] * 2; });
    V.points('foliage', fp, fc, fs, { world: true, soft: true, transparent: true, order: 3, visible: opts.foliage ?? true });
    const n = S.pts.length, pp = new Float32Array(n * 3), pc = new Float32Array(n * 4), ps = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      pp.set(S.pts[i], i * 3);
      const d = S.r[i] * 2;
      ps[i] = 0.022 + 2.2 * d;
      let c;
      if (opts.state) c = T.STATE_COL[opts.state[Math.min(i, opts.state.length - 1)]] || T.STATE_COL[0];
      else { const t = Math.min(1, d / 0.04); c = [0.55 + 0.35 * t, 0.62 + 0.2 * t, 0.58 + 0.1 * t, 0.85]; }
      pc.set(c, i * 4);
    }
    V.points('gt', pp, pc, ps, { world: true });
    // start / goal
    const sg = new Float32Array([...S.start, ...S.goal]);
    V.points('sg', sg, new Float32Array([0.35, 0.69, 1, 1, 0.24, 0.86, 0.59, 1]), 14, {});
  };

  T.drawCloud = function (V, name, pts, color, size = 4, opts = {}) {
    if (!pts || !pts.length) { V.clearLayer(name); return; }
    const n = pts.length, p = new Float32Array(n * 3), c = new Float32Array(n * 4);
    for (let i = 0; i < n; i++) { p.set(pts[i], i * 3); c.set(typeof color === 'function' ? color(i) : color, i * 4); }
    V.points(name, p, c, size, opts);
  };
  T.drawSegs = function (V, name, segs, opts = {}) {      // segs: {P:[],C:[]}
    if (!segs.P.length) { V.clearLayer(name); return; }
    V.lines(name, new Float32Array(segs.P), new Float32Array(segs.C), opts);
  };

  T.legend = function (el, rows) {
    el.innerHTML = rows.map(([c, t, k]) => `<div class="legend-row"><span class="sw ${k || ''}" style="background:${c}"></span>${t}</div>`).join('');
  };
  T.layerToggles = function (el, V, items) {
    el.innerHTML = '<div style="color:var(--text);font-weight:600;margin-bottom:4px">Layers</div>' +
      items.map(([k, lab, on]) => `<label><input type="checkbox" data-l="${k}" ${on ? 'checked' : ''}>${lab}</label>`).join('');
    el.querySelectorAll('input').forEach(i => {
      const apply = () => i.dataset.l.split(',').forEach(k => V.setVisible(k, i.checked));
      i.addEventListener('change', apply);
    });
    el.applyAll = () => el.querySelectorAll('input').forEach(i => i.dataset.l.split(',').forEach(k => V.setVisible(k, i.checked)));
  };

  // --------------------------------------------------------------- status
  T.status = null;
  async function refreshStatus() {
    try {
      const s = await T.api('/api/status');
      T.status = s;
      $('#st-backend').className = 'dot ok'; $('#st-torch').textContent = `torch ${s.torch.split('+')[0]} · ${s.device}`;
      $('#st-model').className = 'dot ' + (s.model_loaded ? 'ok' : s.model_on_disk ? 'warn' : 'err');
      $('#st-results').className = 'dot ' + (s.results ? 'ok' : 'warn');
      return s;
    } catch (e) { $('#st-backend').className = 'dot err'; }
  }
  T.refreshStatus = refreshStatus;

  // -------------------------------------------------------------- overview
  const STAGES = [
    ['1', 'Partially observable forest', 'Occlusion, slender branches and GNSS denial define the decision event C(π,G,ξ).', 'belief'],
    ['2', 'Multimodal sensing', 'Stereo detection with pixel-width physics, depth holes and a 3-state ray map m_seen.', 'belief'],
    ['3', 'Branch-graph posterior', 'MDN-ensemble completion, connectivity / taper priors, K-way mixture, unknown floor p_U.', 'belief'],
    ['4', 'Trunk-anchored localization', 'Sliding-window robust factors, ambiguous-match rejection, r_inflate from P_t.', 'loc'],
    ['5', 'Counterfactual active perception', 'Q_view = ÎG_𝒞 − costs − risk over safe yaw, side-step and climb maneuvers.', 'active'],
    ['6', 'Chance-constrained NMPC', 'Finite-sample screening U_k ≤ ε, cost J, CBF-style supervisor, brake / retreat.', 'nav'],
  ];
  function drawPipeline() {
    $('#pipeline').innerHTML = STAGES.map(s => `<div class="stage" data-goto="${s[3]}"><div class="num">${s[0]}</div><h4>${s[1]}</h4><p>${s[2]}</p></div>`).join('');
    $$('#pipeline .stage').forEach(b => b.addEventListener('click', () => T.go(b.dataset.goto)));
  }

  T.results = null;
  T.loadResults = async function () {
    const r = await T.api('/api/results');
    T.results = r.empty ? null : r;
    T.paper = r.paper;
    return T.results;
  };

  function kpi(label, sim, paper, sub, frac) {
    return `<div class="kpi"><div class="k-label">${label}</div><div class="k-val">${sim}</div><div class="k-sub">${sub} · paper <b>${paper}</b></div><div class="bar" style="width:${Math.max(4, Math.min(100, (frac || 0) * 100))}%"></div></div>`;
  }
  T.drawOverview = function () {
    const R = T.results, P = T.paper;
    if (!P) return;
    if (!R) {
      $('#kpis').innerHTML = `<div class="card" style="grid-column:span 4">No replication results yet — open <b>Replication</b> and start a run.</div>`;
      return;
    }
    const nv = R.navigation || {}, pc = R.perception || {}, cal = (R.calibration || {}).thicket || {};
    const th = nv.thicket || {}, en = nv.enh2026 || {};
    const red = en.coll_per_km ? 1 - th.coll_per_km / en.coll_per_km : null;
    const fnT = (pc.thicket || {}).crit_FN, fnD = (pc.det || {}).crit_FN;
    $('#kpis').innerHTML = [
      kpi('THICKET mission success', T.pct(th.success), '93.0%', `n = ${th.n} episodes`, th.success),
      kpi('Collision reduction vs 2026 baseline', red === null ? '—' : T.pct(red), '66.7%', `${T.f(en.coll_per_km, 1)} → ${T.f(th.coll_per_km, 1)} /km`, red),
      kpi('Critical FN (perception)', fnT ? T.f(fnT.mean, 3) : '—', '0.096', `deterministic ${fnD ? T.f(fnD.mean, 3) : '—'}`, fnT ? 1 - fnT.mean : 0),
      kpi('Thin-branch recall', pc.thicket ? T.f(pc.thicket.thin_recall.mean, 3) : '—', '0.843', `det. ${pc.det ? T.f(pc.det.thin_recall.mean, 3) : '—'}`, pc.thicket ? pc.thicket.thin_recall.mean : 0),
      kpi('Collision-risk ECE', T.f(cal.ece, 3), '0.028', `${cal.n || 0} candidate trajectories`, 1 - (cal.ece || 0) * 5),
      kpi('p95 latency (Python CPU)', th.p95_ms ? `${T.f(th.p95_ms, 0)} ms` : '—', '94.8 ms', 'capture → command', Math.min(1, 94.8 / (th.p95_ms || 1e9))),
      kpi('Decision VOI', T.f(th.voi, 3), '0.184', `${th.n_maneuvers || 0} sensing maneuvers`, th.voi * 3),
      kpi('Field-proxy success', T.pct((nv.field || {}).success), '83.3%', 'shifted simulation', (nv.field || {}).success),
    ].join('');
    const keys = ['sevae', 'enh2026', 'lidar_occ', 'thicket_passive', 'thicket'];
    const lab = { sevae: 'seVAE-ORACLE', enh2026: '2026-style', lidar_occ: 'LiDAR+occ.', thicket_passive: 'THICKET passive', thicket: 'THICKET' };
    const tr = [{ type: 'bar', name: 'Simulator', x: keys.map(k => lab[k]), y: keys.map(k => (nv[k] || {}).success * 100), marker: { color: keys.map(k => T.C[k]) },
      error_y: { type: 'data', array: keys.map(k => (nv[k] || {}).success_ci * 100), color: '#6d857c' } }];
    if (T.showPaper()) tr.push({ type: 'scatter', mode: 'markers', name: 'Paper', x: keys.map(k => lab[k]), y: keys.map(k => P.navigation[k].success * 100), marker: { symbol: 'diamond-open', size: 11, color: '#e6f1ec', line: { width: 2 } } });
    T.plot('ov-nav', tr, { yaxis: { title: { text: 'Success (%)' }, range: [0, 105] }, margin: { b: 60 } });
    const pk = ['rgb', 'semdepth', 'topo', 'det', 'thicket'];
    const plab = { rgb: 'RGB seg.', semdepth: 'Sem. depth', topo: 'Topology-aware', det: 'Det. graph', thicket: 'THICKET' };
    const tr2 = [{ type: 'bar', name: 'Simulator', x: pk.map(k => plab[k]), y: pk.map(k => (pc[k] || {}).crit_FN ? pc[k].crit_FN.mean : null), marker: { color: pk.map(k => T.C[k]) } }];
    if (T.showPaper()) tr2.push({ type: 'scatter', mode: 'markers', name: 'Paper', x: pk.map(k => plab[k]), y: pk.map(k => P.perception[k].crit_FN), marker: { symbol: 'diamond-open', size: 11, color: '#e6f1ec', line: { width: 2 } } });
    T.plot('ov-fn', tr2, { yaxis: { title: { text: 'Critical FN rate' } }, margin: { b: 60 } });
  };

  // hero: slowly rotating forest from the default scene
  T.hero = null;
  T.drawHero = function (S) {
    if (!T.hero) {
      const cv = document.createElement('canvas'); $('#hero-viz').appendChild(cv);
      T.hero = new T.GLView(cv, { target: [6, 0, 2], dist: 13, az: -2.4, el: 0.42, bg: [0.02, 0.043, 0.04, 1] });
      const spin = () => { if ($('#view-overview').classList.contains('active')) { T.hero.az += 0.0016; T.hero.dirty = true; } requestAnimationFrame(spin); };
      spin();
    }
    T.drawForest(T.hero, S.scene, { state: S.state });
    T.drawCloud(T.hero, 'obs', S.obs, [0.24, 0.86, 0.59, 1], 0.05, { world: true });
    T.drawCloud(T.hero, 'hyp', S.hyp, i => T.sampleColor(S.hyp_m[i], S.M, 0.75), 0.045, { world: true, transparent: true });
  };

  // ------------------------------------------------------------------ boot
  window.addEventListener('DOMContentLoaded', async () => {
    T.bindOutputs();
    drawPipeline();
    $('#show-paper').addEventListener('change', () => { T.drawOverview(); if (T.redrawStudy) T.redrawStudy(); });
    const s = await refreshStatus();
    setInterval(refreshStatus, 15000);
    if (s) {
      const fill = (id, obj) => { const el = document.getElementById(id); if (el) el.innerHTML = Object.entries(obj).map(([k, v]) => `<option value="${k}">${v}</option>`).join(''); };
      fill('b-method', s.perception_methods); $('#b-method').value = 'thicket';
      fill('n-method', s.methods); $('#n-method').value = 'thicket';
      fill('n-stress', s.stress); fill('n-abl', s.ablations);
    }
    try { await T.loadResults(); } catch (e) { }
    T.drawOverview();
    if (T.bootBelief) T.bootBelief();
  });
})();
