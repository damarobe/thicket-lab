/* THICKET Lab - Replication (E1-E6) and Runtime (E7) */
(function () {
  'use strict';
  const T = window.THK, $ = T.$;
  const NAVK = ['sevae', 'enh2026', 'lidar_occ', 'thicket_passive', 'thicket'];
  const NAVL = { sevae: 'seVAE-ORACLE', enh2026: '2026-style baseline', lidar_occ: 'LiDAR + occupancy', thicket_passive: 'THICKET w/o active', thicket: 'THICKET full', field: 'Field proxy' };
  const PK = ['rgb', 'semdepth', 'topo', 'det', 'thicket'];
  const PL = { rgb: 'RGB segmentation', semdepth: 'Semantic depth', topo: 'Topology-aware', det: 'Deterministic graph', thicket: 'THICKET' };
  const ABK = ['full', 'no_connectivity', 'no_diversity', 'no_active', 'no_landmark', 'no_unknown', 'no_supervisor'];
  const ABL = { full: 'Full THICKET', no_connectivity: 'Connectivity prior', no_diversity: 'Belief diversity', no_active: 'Active-view policy', no_landmark: 'Landmark localization', no_unknown: 'Unknown-space mask', no_supervisor: 'Safety supervisor' };
  const ROBK = ['nominal', 'thin', 'dropout', 'lowlight', 'wind', 'offset', 'species'];
  const PAPER_MK = { symbol: 'diamond-open', size: 11, color: '#e6f1ec', line: { width: 2 } };
  let tab = 'perc';

  const cell = (v, ci, d, pap, pd) => {
    let s = v === null || v === undefined ? '—' : T.f(v, d);
    if (ci) s += `<span class="ci"> ±${T.f(ci, d)}</span>`;
    if (T.showPaper() && pap !== undefined) s += `<span class="pap">[${pap === null ? '—' : T.f(pap, pd ?? d)}]</span>`;
    return s;
  };
  const noRes = id => { const el = document.getElementById(id); if (el) el.innerHTML = '<div class="muted" style="padding:20px">No results yet — start a run above.</div>'; };

  // ------------------------------------------------------------ perception
  function drawPerc(R, P) {
    const pc = R.perception;
    if (!pc) return noRes('r-perc-table');
    const cols = [['mIoU', 'mIoU ↑', 3, 1], ['thin_recall', 'Thin recall ↑', 3, 1], ['skel_F1', 'Skel. F₁ ↑', 3, 1], ['CD_cm', '3D CD (cm) ↓', 2, -1],
      ['edge_F1', 'Edge F₁ ↑', 3, 1], ['crit_FN', 'Critical FN ↓', 3, -1], ['coverage', 'Coverage ↑', 3, 1], ['precision', 'Precision ↑', 3, 1]];
    const best = {};
    cols.forEach(([k, , , dir]) => {
      const vals = PK.map(m => pc[m] && pc[m][k] ? pc[m][k].mean : null).filter(v => v !== null);
      best[k] = vals.length ? (dir > 0 ? Math.max(...vals) : Math.min(...vals)) : null;
    });
    $('#r-perc-table').innerHTML = '<tr><th>Method</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '<th>n scenes</th></tr>' + PK.map(m => {
      const r = pc[m] || {};
      return `<tr class="${m === 'thicket' ? 'hl' : ''}"><td>${P.perception[m].label}</td>` + cols.map(([k, , d]) => {
        const x = r[k];
        const v = x ? x.mean : null;
        const cls = v !== null && Math.abs(v - best[k]) < 1e-9 ? 'best' : '';
        return `<td class="${cls}">${cell(v, x ? x.ci : null, d, P.perception[m][k])}</td>`;
      }).join('') + `<td>${r.mIoU ? r.mIoU.n : '—'}</td></tr>`;
    }).join('');
    // Fig. 3: three dot-plot panels
    const panels = [[['mIoU', 'mIoU'], ['thin_recall', 'Thin recall']], [['skel_F1', 'Skeleton F₁'], ['edge_F1', 'Graph-edge F₁']], [['crit_FN', 'Critical FN rate']]];
    const tr = [];
    const syms = ['circle', 'diamond'];
    panels.forEach((pan, pi) => {
      const ax = pi === 0 ? '' : pi + 1;
      pan.forEach(([k, lab], j) => {
        const off = pan.length > 1 ? (j === 0 ? 0.16 : -0.16) : 0;
        const ys = PK.map((m, i) => 4 - i + off);
        tr.push({ type: 'scatter', mode: 'markers', name: lab, legendgroup: lab, x: PK.map(m => pc[m] && pc[m][k] ? pc[m][k].mean : null), y: ys,
          error_x: { type: 'data', array: PK.map(m => pc[m] && pc[m][k] ? pc[m][k].ci : 0), color: j ? '#8aa39a' : '#cfe3db', thickness: 1.5, width: 3 },
          marker: { symbol: syms[j], size: 10, color: j ? '#f5b041' : '#3ddc97', line: { color: '#000', width: 0.5 } }, xaxis: 'x' + ax, yaxis: 'y' + ax });
        if (T.showPaper()) tr.push({ type: 'scatter', mode: 'markers', name: 'paper ' + lab, legendgroup: 'paper', showlegend: pi === 0 && j === 0, x: PK.map(m => P.perception[m][k]), y: ys,
          marker: Object.assign({}, PAPER_MK, { size: 9 }), xaxis: 'x' + ax, yaxis: 'y' + ax, hovertemplate: 'paper %{x:.3f}<extra></extra>' });
      });
    });
    const D = [[0.72, 0.96], [0.38, 0.62], [0.04, 0.28]];
    const yax = d => ({ ...T.AX, domain: d, tickvals: [4, 3, 2, 1, 0], ticktext: PK.map(m => PL[m]), range: [-0.6, 4.6], gridcolor: '#1b2b27' });
    const titles = ['(a) Semantic perception ↑  ·  ● mIoU   ◆ thin recall', '(b) Structural reconstruction ↑  ·  ● skeleton F₁   ◆ graph-edge F₁', '(c) Collision-critical omissions ↓  ·  critical FN rate'];
    T.plot('r-perc-plot', tr, {
      margin: { l: 140, t: 40, b: 30 }, showlegend: false,
      yaxis: yax(D[0]), yaxis2: yax(D[1]), yaxis3: yax(D[2]),
      xaxis: { anchor: 'y' }, xaxis2: Object.assign({ anchor: 'y2' }, T.AX), xaxis3: Object.assign({ anchor: 'y3' }, T.AX),
      annotations: titles.map((t, i) => ({ text: t + (T.showPaper() && i === 0 ? '   ◇ paper' : ''), xref: 'paper', yref: 'paper', x: 0, y: D[i][1] + 0.035, xanchor: 'left', yanchor: 'bottom', showarrow: false, font: { size: 11.5, color: '#cfe3db' } })),
    });
  }

  // ------------------------------------------------------------ navigation
  function drawNav(R, P) {
    const nv = R.navigation;
    if (!nv) return noRes('r-nav-table');
    const keys = [...NAVK, 'field'];
    const cols = [['success', 'Success (%)', 1, 100], ['coll_per_km', 'Coll./km', 2, 1], ['time_s', 'Time (s)', 1, 1], ['view_move_m', 'View move (m)', 1, 1],
      ['p95_ms', 'p95 (ms)', 1, 1], ['stop_rate', 'Stop rate (%)', 1, 100], ['crit_FN', 'Crit. FN', 3, 1], ['n', 'n', 0, 1]];
    $('#r-nav-table').innerHTML = '<tr><th>Method / evidence tier</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>' + keys.map(k => {
      const r = nv[k] || {}, p = P.navigation[k] || {};
      return `<tr class="${k === 'thicket' ? 'hl' : ''}"><td>${r.label || NAVL[k]}</td>` + cols.map(([c, , d, s]) => {
        let v = r[c]; if (v !== null && v !== undefined) v *= s;
        let pv = p[c]; if (pv !== null && pv !== undefined) pv *= s;
        let ci = null;
        if (c === 'success') ci = r.success_ci * 100;
        if (c === 'time_s') ci = r.time_sd;
        if (c === 'view_move_m' && k.startsWith('thicket') || (c === 'view_move_m' && k === 'field')) ci = r.view_move_sd;
        if (c === 'view_move_m' && !(k === 'thicket' || k === 'field')) { v = null; }
        return `<td>${cell(v, ci, d, c === 'n' || c === 'stop_rate' || c === 'crit_FN' ? undefined : pv)}</td>`;
      }).join('') + '</tr>';
    }).join('');
    const x = keys.map(k => NAVL[k]);
    const sc = [{ type: 'bar', name: 'simulator', x, y: keys.map(k => (nv[k] || {}).success * 100), marker: { color: keys.map(k => T.C[k]) },
      error_y: { type: 'data', array: keys.map(k => (nv[k] || {}).success_ci * 100), color: '#6d857c' } }];
    if (T.showPaper()) sc.push({ type: 'scatter', mode: 'markers', name: 'paper', x, y: keys.map(k => P.navigation[k].success * 100), marker: PAPER_MK });
    T.plot('r-nav-succ', sc, { yaxis: { range: [0, 105], title: { text: 'success (%)' } }, margin: { b: 70 } });
    const cc = [{ type: 'bar', name: 'simulator', x, y: keys.map(k => (nv[k] || {}).coll_per_km), marker: { color: keys.map(k => T.C[k]) } }];
    if (T.showPaper()) cc.push({ type: 'scatter', mode: 'markers', name: 'paper', x, y: keys.map(k => P.navigation[k].coll_per_km), marker: PAPER_MK, yaxis: 'y' });
    T.plot('r-nav-coll', cc, { yaxis: { title: { text: 'collisions / km' } }, margin: { b: 70 } });
    const tt = keys.map(k => ({ type: 'scatter', mode: 'markers+text', name: NAVL[k], x: [(nv[k] || {}).coll_per_km], y: [(nv[k] || {}).success * 100], text: [NAVL[k]], textposition: 'top center',
      textfont: { size: 10, color: T.C[k] }, marker: { size: 13, color: T.C[k], line: { color: '#000', width: 1 } }, showlegend: false }));
    if (T.showPaper()) keys.forEach(k => tt.push({ type: 'scatter', mode: 'markers', x: [P.navigation[k].coll_per_km], y: [P.navigation[k].success * 100], marker: Object.assign({}, PAPER_MK, { color: T.C[k] }), showlegend: false, hovertemplate: 'paper ' + NAVL[k] + '<extra></extra>' }));
    T.plot('r-nav-trade', tt, { xaxis: { title: { text: 'collisions / km (log)' }, type: 'log' }, yaxis: { title: { text: 'success (%)' } } });
    T.plot('r-nav-comp', [
      { type: 'bar', name: 'success', x, y: keys.map(k => (nv[k] || {}).success * 100), marker: { color: '#3ddc97' } },
      { type: 'bar', name: 'collision', x, y: keys.map(k => (nv[k] || {}).collision_rate * 100), marker: { color: '#ff6b8a' } },
      { type: 'bar', name: 'timeout / stopped', x, y: keys.map(k => (nv[k] || {}).timeout_rate * 100), marker: { color: '#f5b041' } }],
    { barmode: 'stack', yaxis: { title: { text: '% of episodes' } }, margin: { b: 70 } });
  }

  // -------------------------------------------------------------- ablation
  function drawAbl(R, P) {
    const ab = R.ablation;
    if (!ab) return noRes('r-abl-table');
    const cols = [['success', 'Success ↑', 3], ['crit_FN', 'Critical FN ↓', 3], ['voi', 'VOI ↑', 3], ['coll_per_km', 'Coll./km', 2], ['stop_rate', 'Stop rate', 3], ['n_maneuvers', 'Maneuvers', 0]];
    $('#r-abl-table').innerHTML = '<tr><th>Configuration</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>' + ABK.map(k => {
      const r = ab[k] || {}, p = P.ablation[k] || {};
      return `<tr class="${k === 'full' ? 'hl' : ''}"><td>${r.label || k}</td>` + cols.map(([c, , d]) => `<td>${cell(r[c], c === 'success' ? r.success_ci : null, d, p[c])}</td>`).join('') + '</tr>';
    }).join('');
    const metrics = [['success', '(a) Mission success (%)', 100], ['crit_FN', '(b) Critical false negatives (%)', 100], ['voi', '(c) Realised decision VOI', 1]];
    const tr = [], shapes = [];
    const keys = ABK.slice(1);
    metrics.forEach(([m, lab, s], i) => {
      const ax = i ? i + 1 : '';
      const ref = ab.full[m] * s;
      const vals = keys.map(k => (ab[k] || {})[m] * s);
      const d = vals.map(v => v - ref);
      const worst = m === 'crit_FN' ? Math.max(...d) : Math.min(...d);
      tr.push({ type: 'bar', orientation: 'h', base: ref, x: d, y: keys.map(k => ABL[k]), xaxis: 'x' + ax, yaxis: 'y' + ax, showlegend: false,
        marker: { color: d.map(v => v === worst ? '#3ddc97' : '#4a6a60') }, text: d.map(v => (v >= 0 ? '+' : '') + v.toFixed(m === 'voi' ? 3 : 1)), textposition: 'outside',
        textfont: { size: 10 }, hovertemplate: '%{y}: %{x:+.3f}<extra></extra>', cliponaxis: false });
      shapes.push({ type: 'line', xref: 'x' + ax, yref: `y${ax} domain`, x0: ref, x1: ref, y0: 0, y1: 1, line: { color: '#fff', dash: 'dash', width: 1 } });
      if (T.showPaper()) {
        const pr = P.ablation.full[m] * s;
        tr.push({ type: 'scatter', mode: 'markers', x: keys.map(k => P.ablation[k][m] * s - pr + ref), y: keys.map(k => ABL[k]), xaxis: 'x' + ax, yaxis: 'y' + ax,
          marker: Object.assign({}, PAPER_MK, { size: 9 }), name: 'paper Δ (anchored)', showlegend: i === 0, hovertemplate: 'paper Δ %{customdata:+.3f}<extra></extra>', customdata: keys.map(k => (P.ablation[k][m] - P.ablation.full[m]) * s) });
      }
    });
    const D = [[0.72, 0.96], [0.38, 0.62], [0.04, 0.28]];
    const ya = d => ({ ...T.AX, domain: d, autorange: 'reversed', tickfont: { size: 10.5 }, type: 'category' });
    T.plot('r-abl-plot', tr, { margin: { l: 150, t: 40, b: 30, r: 50 }, yaxis: ya(D[0]), yaxis2: ya(D[1]), yaxis3: ya(D[2]), shapes, showlegend: false,
      xaxis: { anchor: 'y' }, xaxis2: Object.assign({ anchor: 'y2' }, T.AX), xaxis3: Object.assign({ anchor: 'y3' }, T.AX),
      annotations: metrics.map(([, lab], i) => ({ text: lab + '  ·  bar: full → ablated, dashed: full model' + (T.showPaper() ? ', ◇ paper Δ anchored at sim. full' : ''), xref: 'paper', yref: 'paper', x: 0, y: D[i][1] + 0.035,
        xanchor: 'left', yanchor: 'bottom', showarrow: false, font: { size: 11.5, color: '#cfe3db' } })) });
  }

  // ----------------------------------------------------------- sensitivity
  function drawSens(R, P) {
    const pc = R.perception, oc = R.occlusion;
    if (pc) {
      const bins = ['4-10', '10-20', '>20'], M = ['rgb', 'det', 'thicket'], off = { rgb: -0.22, det: 0, thicket: 0.22 };
      const tr = [];
      M.forEach(m => {
        tr.push({ type: 'scatter', mode: 'lines+markers', name: PL[m], x: bins.map((b, i) => i + off[m]), y: bins.map(b => pc[m].bins[b] ? pc[m].bins[b].mean : null),
          error_y: { type: 'data', array: bins.map(b => pc[m].bins[b] ? pc[m].bins[b].ci : 0), color: T.C[m] }, line: { color: T.C[m], width: 1, dash: 'dot' }, marker: { color: T.C[m], size: 10 } });
        if (T.showPaper()) tr.push({ type: 'scatter', mode: 'markers', name: 'paper ' + PL[m], x: bins.map((b, i) => i + off[m]), y: P.diameter[m], marker: Object.assign({}, PAPER_MK, { color: T.C[m], size: 9 }), showlegend: false });
      });
      T.plot('r-diam', tr, { xaxis: { tickvals: [0, 1, 2], ticktext: ['4–10 mm (thin)', '10–20 mm', '> 20 mm'], title: { text: 'branch diameter' } }, yaxis: { title: { text: 'branch recall (coverage)' }, range: [0, 1.02] },
        shapes: [{ type: 'rect', x0: -0.5, x1: 0.5, y0: 0, y1: 1.02, fillcolor: 'rgba(255,107,138,0.06)', line: { width: 0 } }] });
    }
    if (oc) {
      const lv = ['Low', 'Moderate', 'High', 'Extreme'], M = ['rgb', 'det', 'thicket'];
      const tr = [];
      M.forEach(m => {
        tr.push({ type: 'scatter', mode: 'lines+markers', name: PL[m], x: lv, y: lv.map(l => oc[l][m].mean), error_y: { type: 'data', array: lv.map(l => oc[l][m].ci || 0) }, line: { color: T.C[m], width: 2 }, marker: { size: 9, color: T.C[m] } });
        if (T.showPaper()) tr.push({ type: 'scatter', mode: 'lines+markers', name: 'paper ' + PL[m], x: lv, y: P.occlusion[m], line: { color: T.C[m], dash: 'dot', width: 1 }, marker: Object.assign({}, PAPER_MK, { color: T.C[m], size: 8 }), showlegend: false });
      });
      T.plot('r-occ', tr, { yaxis: { title: { text: 'critical FN rate' } }, xaxis: { title: { text: 'occlusion severity' } } });
      const rel = (m, src) => lv.map((l, i) => { const a = src === 'p' ? P.occlusion[m][i] : oc[l][m].mean, b = src === 'p' ? P.occlusion.rgb[i] : oc[l].rgb.mean; return b > 0 ? 100 * (1 - a / b) : null; });
      const tr2 = [{ type: 'bar', name: PL.det, x: lv, y: rel('det'), marker: { color: T.C.det } }, { type: 'bar', name: PL.thicket, x: lv, y: rel('thicket'), marker: { color: T.C.thicket } }];
      if (T.showPaper()) { tr2.push({ type: 'scatter', mode: 'markers', name: 'paper det.', x: lv, y: rel('det', 'p'), marker: Object.assign({}, PAPER_MK, { color: T.C.det }) }); tr2.push({ type: 'scatter', mode: 'markers', name: 'paper THICKET', x: lv, y: rel('thicket', 'p'), marker: Object.assign({}, PAPER_MK, { color: T.C.thicket }) }); }
      T.plot('r-occ-rel', tr2, { barmode: 'group', yaxis: { title: { text: 'reduction vs RGB (%)' }, range: [0, 105] } });
    }
  }

  // ------------------------------------------------------------ robustness
  function heat(id, rows) {
    const cols = [['coll_per_km', 'Coll./km ↓'], ['ece', 'ECE ↓'], ['stop_rate', 'Stop rate (%) ↓']];
    const z = [], txt = [];
    const ranges = cols.map(([k]) => { const v = rows.map(r => r[k]).filter(x => x !== null); return [Math.min(...v), Math.max(...v)]; });
    rows.forEach(r => { z.push(cols.map(([k], j) => r[k] === null ? null : (r[k] - ranges[j][0]) / ((ranges[j][1] - ranges[j][0]) || 1))); txt.push(cols.map(([k]) => T.f(r[k], k === 'ece' ? 3 : k === 'stop_rate' ? 1 : 2))); });
    T.plot(id, [{ type: 'heatmap', z, x: cols.map(c => c[1]), y: rows.map(r => r.label), text: txt, texttemplate: '%{text}', textfont: { size: 12, family: 'JetBrains Mono' },
      colorscale: [[0, '#14231f'], [0.5, '#7c2034'], [1, '#ff6b8a']], showscale: false, xgap: 3, ygap: 3, hovertemplate: '%{y} · %{x}: %{text}<extra></extra>' }],
    { margin: { l: 180, t: 30, b: 20 }, yaxis: { autorange: 'reversed' }, xaxis: { side: 'top' } });
  }
  function drawRob(R, P) {
    const rb = R.robustness;
    if (!rb) return noRes('r-rob-sim');
    heat('r-rob-sim', ROBK.map(k => rb[k]));
    heat('r-rob-paper', ROBK.map(k => P.robustness[k]));
    const tr = [{ type: 'scatter', mode: 'markers+text', name: 'simulator', x: ROBK.map(k => rb[k].stop_rate), y: ROBK.map(k => rb[k].coll_per_km), text: ROBK.map(k => rb[k].label), textposition: ROBK.map((_, i) => ['top center', 'bottom center', 'middle right', 'top left'][i % 4]),
      textfont: { size: 10 }, marker: { size: 12, color: '#3ddc97', line: { color: '#000', width: 1 } } }];
    if (T.showPaper()) tr.push({ type: 'scatter', mode: 'markers', name: 'paper', x: ROBK.map(k => P.robustness[k].stop_rate), y: ROBK.map(k => P.robustness[k].coll_per_km), marker: PAPER_MK, text: ROBK.map(k => P.robustness[k].label), hovertemplate: 'paper %{text}<extra></extra>' });
    T.plot('r-rob-scatter', tr, { xaxis: { title: { text: 'emergency-stop rate (%) — caution' } }, yaxis: { title: { text: 'collisions / km — unsafety' } } });
  }

  // ------------------------------------------------------------ calibration
  function drawCal(R, P) {
    const c = R.calibration;
    if (!c) return noRes('r-rel');
    const tr = [{ type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], line: { color: '#8aa39a', dash: 'dash' }, name: 'ideal' }];
    const add = (k, name, col, sym) => { if (!c[k]) return; tr.push({ type: 'scatter', mode: 'lines+markers', name: `${name} (ECE ${T.f(c[k].ece, 3)})`, x: c[k].reliability.map(b => b.conf), y: c[k].reliability.map(b => b.acc),
      marker: { size: c[k].reliability.map(b => 6 + Math.sqrt(b.n) / 2), color: col, symbol: sym }, line: { color: col }, text: c[k].reliability.map(b => 'n=' + b.n), hovertemplate: 'pred %{x:.3f} obs %{y:.3f} %{text}<extra></extra>' }); };
    add('deterministic', 'Deterministic graph', '#5ab0ff', 'square'); add('thicket', 'THICKET', '#3ddc97', 'circle');
    const ann = T.showPaper() ? [{ xref: 'paper', yref: 'paper', x: 0.02, y: 0.98, xanchor: 'left', showarrow: false, align: 'left', font: { size: 11, color: '#8aa39a' },
      text: `paper ECE: deterministic ${P.calibration.ece_det} · THICKET ${P.calibration.ece_thicket}` }] : [];
    T.plot('r-rel', tr, { xaxis: { title: { text: 'mean predicted collision probability' }, range: [0, 1] }, yaxis: { title: { text: 'observed collision frequency' }, range: [0, 1] }, annotations: ann });
    const rc = [];
    if (c.deterministic) rc.push({ type: 'scatter', mode: 'lines+markers', name: 'Deterministic graph', x: c.deterministic.coverage, y: c.deterministic.risk, line: { color: '#5ab0ff', dash: 'dash' }, marker: { symbol: 'square' } });
    if (c.thicket) rc.push({ type: 'scatter', mode: 'lines+markers', name: 'THICKET', x: c.thicket.coverage, y: c.thicket.risk, line: { color: '#3ddc97', width: 2.5 } });
    if (T.showPaper()) { rc.push({ type: 'scatter', mode: 'markers', name: 'paper det.', x: [0.5, 0.8], y: [P.calibration.risk_cov50.det, P.calibration.risk_cov80.det], marker: Object.assign({}, PAPER_MK, { color: '#5ab0ff' }) }); rc.push({ type: 'scatter', mode: 'markers', name: 'paper THICKET', x: [0.5, 0.8], y: [P.calibration.risk_cov50.thicket, P.calibration.risk_cov80.thicket], marker: Object.assign({}, PAPER_MK, { color: '#3ddc97' }) }); }
    T.plot('r-rc', rc, { xaxis: { title: { text: 'coverage (accepted fraction of candidates)' } }, yaxis: { title: { text: 'cost-weighted selective risk' } },
      shapes: [{ type: 'rect', x0: 0.6, x1: 0.8, y0: 0, y1: 1, yref: 'paper', fillcolor: 'rgba(90,176,255,0.07)', line: { width: 0 } }] });
    const ab = R.ablation;
    if (ab) {
      const vt = [{ type: 'bar', name: 'simulator', x: ABK.map(k => ABL[k]), y: ABK.map(k => (ab[k] || {}).voi), marker: { color: ABK.map(k => k === 'full' ? '#3ddc97' : '#4a6a60') }, text: ABK.map(k => ((ab[k] || {}).n_maneuvers || 0) + ' man.'), textposition: 'outside' }];
      if (T.showPaper()) vt.push({ type: 'scatter', mode: 'markers', name: 'paper', x: ABK.map(k => ABL[k]), y: ABK.map(k => P.ablation[k].voi), marker: PAPER_MK });
      T.plot('r-voi', vt, { yaxis: { title: { text: 'mean VOI per sensing decision' } }, margin: { b: 70 } });
    }
  }

  // ----------------------------------------------------------- localization
  function drawLocR(R) {
    const L = R.localization;
    if (!L) return noRes('r-loc-table');
    const cols = [['ATE_rmse_m', 'ATE RMSE (m)', 3], ['RPE5_m', 'RPE-5 (m)', 3], ['yaw_rmse_deg', 'Yaw RMSE (°)', 2], ['nees_violation_frac', 'NEES viol.', 3], ['blackout_drift_m', 'Blackout drift (m)', 3], ['rejected_assoc', 'Rejected', 1], ['mean_r_inflate_m', 'r_inflate (m)', 3]];
    $('#r-loc-table').innerHTML = '<tr><th>Estimator</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>' + Object.entries(L.summary).map(([k, v]) =>
      `<tr class="${k === 'thicket' ? 'hl' : ''}"><td>${T.LOC_LAB[k]}</td>` + cols.map(([c, , d]) => `<td>${v[c] ? cell(v[c].mean, v[c].ci, d) : '—'}</td>`).join('') + '</tr>').join('');
    T.drawLocRun(L.example, { traj: 'r-loc-plot' });
  }

  // -------------------------------------------------------------- forensics
  function drawFor(R) {
    const C = R.collisions;
    if (!C) return noRes('r-for');
    const tr = [];
    NAVK.forEach((k, i) => {
      const L = C[k] || [];
      const mk = (f, name, col, sym) => tr.push({ type: 'scatter', mode: 'markers', name, legendgroup: name, showlegend: i === 0,
        x: L.filter(f).map(() => i + (Math.random() - 0.5) * 0.4), y: L.filter(f).map(c => 2 * c.r_mm), marker: { color: col, size: 10, symbol: sym, line: { color: '#000', width: 0.5 } },
        text: L.filter(f).map(c => `level ${c.level} · edge seen ${(100 * c.edge_detected_frac).toFixed(0)}% · trunk clear ${c.trunk_clear.toFixed(2)} m`), hovertemplate: '%{y:.1f} mm · %{text}<extra></extra>' });
      mk(c => !c.ever_detected, 'never detected', '#ff6b8a', 'circle');
      mk(c => c.ever_detected, 'detected earlier (registration / memory)', '#f5b041', 'diamond');
    });
    T.plot('r-for', tr, { xaxis: { tickvals: NAVK.map((_, i) => i), ticktext: NAVK.map(k => NAVL[k]) }, yaxis: { title: { text: 'struck branch diameter (mm)' }, type: 'log' },
      shapes: [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, y0: 4, y1: 10, fillcolor: 'rgba(255,107,138,0.06)', line: { width: 0 } }] });
  }

  // ---------------------------------------------------------------- runtime
  function drawRuntime(R, P) {
    const rt = R && R.runtime;
    if (!rt) { noRes('rt-stage'); return; }
    const st = ['localize', 'perceive', 'posterior', 'active', 'plan', 'supervise'];
    T.plot('rt-stage', ['p50', 'p95', 'p99'].map((q, i) => ({ type: 'bar', name: q, x: st, y: st.map(s => rt[s][q]), marker: { color: ['#3ddc97', '#5ab0ff', '#ff6b8a'][i] } })),
      { barmode: 'group', yaxis: { title: { text: 'ms per step' } } });
    const e = rt.hist_edges, mids = rt.hist.map((_, i) => (e[i] + e[i + 1]) / 2);
    T.plot('rt-hist', [{ type: 'bar', x: mids, y: rt.hist, marker: { color: '#3ddc97' }, name: 'steps' }],
      { xaxis: { title: { text: 'end-to-end step latency (ms)' } }, yaxis: { title: { text: 'count' } }, showlegend: false,
        shapes: ['p50', 'p95', 'p99'].map((q, i) => ({ type: 'line', x0: rt.total[q], x1: rt.total[q], yref: 'paper', y0: 0, y1: 1, line: { color: ['#fff', '#5ab0ff', '#ff6b8a'][i], dash: 'dot' } })),
        annotations: ['p50', 'p95', 'p99'].map((q, i) => ({ x: rt.total[q], y: 1, yref: 'paper', text: `${q} ${rt.total[q].toFixed(0)}`, showarrow: false, yanchor: 'bottom', font: { size: 10 } })) });
    const rm = R.runtime_methods || {};
    const tr = [{ type: 'bar', name: 'measured p95 (this machine)', x: NAVK.map(k => NAVL[k]), y: NAVK.map(k => rm[k] ? rm[k].p95 : null), marker: { color: NAVK.map(k => T.C[k]) } }];
    if (T.showPaper()) tr.push({ type: 'bar', name: 'reported p95 (Orin-class target)', x: NAVK.map(k => NAVL[k]), y: NAVK.map(k => P.navigation[k].p95_ms), marker: { color: 'rgba(230,241,236,0.25)', line: { color: '#e6f1ec', width: 1 } } });
    T.plot('rt-methods', tr, { barmode: 'group', yaxis: { title: { text: 'ms' } } });
  }

  // ---------------------------------------------------------------- control
  T.redrawStudy = function () {
    const R = T.results, P = T.paper;
    if (!P) return;
    if (!R) { ['r-perc-table', 'r-nav-table', 'r-abl-table', 'r-rob-sim', 'r-rel', 'r-loc-table', 'r-for'].forEach(noRes); drawRuntime(null, P); return; }
    $('#r-meta').innerHTML = `mode <b>${R.mode}</b> · ${R.timestamp} · ${(R.elapsed_s / 60).toFixed(1)} min · ${R.config.n_nav} episodes per configuration · ${R.config.n_percep} perception scenes`;
    const fn = { perc: drawPerc, navt: drawNav, abl: drawAbl, sens: drawSens, rob: drawRob, cal: drawCal, locr: drawLocR, for: drawFor };
    try { fn[tab](R, P); } catch (e) { console.error(e); }
    drawRuntime(R, P);
  };
  T.$$('#r-tabs button').forEach(b => b.addEventListener('click', () => {
    T.$$('#r-tabs button').forEach(x => x.classList.toggle('on', x === b));
    T.$$('.tab-pane').forEach(p => p.classList.toggle('on', p.id === 'tab-' + b.dataset.tab));
    tab = b.dataset.tab; T.redrawStudy();
    setTimeout(() => T.$$('#tab-' + tab + ' .js-plotly-plot').forEach(p => Plotly.Plots.resize(p)), 30);
  }));
  T.$$('.rep-modes button').forEach(b => b.addEventListener('click', async () => {
    const mode = b.dataset.mode;
    const est = { quick: '≈ 4–6 min', standard: '≈ 10–15 min', full: '≈ 25–35 min' }[mode];
    T.toast(`Starting ${mode} replication (${est} on 2 cores)…`);
    T.$$('.rep-modes button').forEach(x => x.disabled = true);
    try {
      const { job } = await T.api('/api/replicate', { mode });
      await T.poll(job, $('#r-job'));
      await T.loadResults(); T.redrawStudy(); T.drawOverview(); T.refreshStatus();
      T.toast('Replication finished — results saved to results/replication.json');
    } catch (e) { T.toast('Replication failed: ' + e.message, true); }
    T.$$('.rep-modes button').forEach(x => x.disabled = false);
  }));
  T.onView.rep = () => T.redrawStudy();
  T.onView.runtime = () => drawRuntime(T.results, T.paper);
})();
