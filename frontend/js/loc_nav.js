/* THICKET Lab - Localization (stage 4), Closed-loop flight (stage 6), Model training */
(function () {
  'use strict';
  const T = window.THK, $ = T.$;

  // ============================ LOCALIZATION ================================
  const LOC_LAB = { dead_reckoning: 'VIO only (no anchoring)', trunk_naive: 'Trunk-anchored, naive assoc.', thicket: 'THICKET robust + rejection', lio: 'LiDAR-inertial (FAST-LIO2-class)' };
  const LOC_COL = { dead_reckoning: '#8aa39a', trunk_naive: '#f5b041', thicket: '#3ddc97', lio: '#5ab0ff' };
  T.LOC_LAB = LOC_LAB; T.LOC_COL = LOC_COL;

  T.drawLocRun = function (o, ids) {
    const dt = o.dt, true_ = o.true, M = o.methods, keys = Object.keys(M);
    const tr = [{ type: 'scatter', mode: 'lines', name: 'Ground truth', x: true_.map(p => p[0]), y: true_.map(p => p[1]), line: { color: '#e6f1ec', width: 2, dash: 'dot' } }];
    keys.forEach(k => tr.push({ type: 'scatter', mode: 'lines', name: LOC_LAB[k], x: M[k].est.map(p => p[0]), y: M[k].est.map(p => p[1]), line: { color: LOC_COL[k], width: 2 } }));
    tr.push({ type: 'scatter', mode: 'markers', name: 'trunks', x: o.trunks.map(t => t[0]), y: o.trunks.map(t => t[1]), marker: { color: '#6d5038', size: o.trunks.map(t => 6 + t[2] * 30), line: { color: '#a07a58', width: 1 } }, hoverinfo: 'skip' });
    if (o.blackout) {
      const b = true_.slice(o.blackout[0], o.blackout[1]);
      tr.push({ type: 'scatter', mode: 'lines', name: 'blackout', x: b.map(p => p[0]), y: b.map(p => p[1]), line: { color: '#ff6b8a', width: 6 }, opacity: 0.35 });
    }
    T.plot(ids.traj, tr, { yaxis: { scaleanchor: 'x', title: { text: 'y (m)' } }, xaxis: { title: { text: 'x (m)' } }, legend: { y: 1.18 } });
    if (!ids.err) return;
    const t = true_.map((_, i) => i * dt);
    const shapes = o.blackout ? [{ type: 'rect', xref: 'x', yref: 'paper', x0: o.blackout[0] * dt, x1: o.blackout[1] * dt, y0: 0, y1: 1, fillcolor: 'rgba(255,107,138,0.08)', line: { width: 0 } }] : [];
    T.plot(ids.err, keys.map(k => ({ type: 'scatter', mode: 'lines', name: LOC_LAB[k], x: t, y: M[k].err, line: { color: LOC_COL[k], width: 2 } })),
      { shapes, xaxis: { title: { text: 'time (s)' } }, yaxis: { title: { text: '‖p̂ − p‖ (m)' } }, legend: { y: 1.18 } });
    if (ids.sig) {
      const sk = ['dead_reckoning', 'thicket'];
      const tr3 = [];
      sk.forEach(k => {
        tr3.push({ type: 'scatter', mode: 'lines', name: `σ_xy ${k === 'thicket' ? 'THICKET' : 'VIO'}`, x: t, y: M[k].sigma, line: { color: LOC_COL[k], width: 2 } });
        tr3.push({ type: 'scatter', mode: 'lines', name: `r_inflate ${k === 'thicket' ? 'THICKET' : 'VIO'}`, x: t, y: M[k].r_inflate, line: { color: LOC_COL[k], width: 1.5, dash: 'dash' } });
      });
      T.plot(ids.sig, tr3, { shapes, xaxis: { title: { text: 'time (s)' } }, yaxis: { title: { text: 'm' } }, legend: { y: 1.2 } });
    }
    if (ids.nees) {
      const th = M.thicket;
      T.plot(ids.nees, [
        { type: 'scatter', mode: 'lines', name: 'NEES THICKET', x: t, y: th.nees.map(v => Math.max(v, 1e-3)), line: { color: '#3ddc97' } },
        { type: 'scatter', mode: 'lines', name: 'NEES VIO', x: t, y: M.dead_reckoning.nees.map(v => Math.max(v, 1e-3)), line: { color: '#8aa39a' } },
        { type: 'bar', name: 'associations', x: t, y: th.assoc, yaxis: 'y2', marker: { color: 'rgba(90,176,255,0.45)' } },
        { type: 'bar', name: 'rejected', x: t, y: th.rejected, yaxis: 'y2', marker: { color: 'rgba(255,107,138,0.8)' } },
      ], { shapes: shapes.concat([{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 9.21, y1: 9.21, line: { color: '#f5b041', dash: 'dot', width: 1 } }]),
        yaxis: { type: 'log', title: { text: 'NEES (χ²₂ 99 % = 9.21)' } }, yaxis2: { overlaying: 'y', side: 'right', showgrid: false, title: { text: 'count' }, range: [0, 8] },
        barmode: 'stack', xaxis: { title: { text: 'time (s)' } }, legend: { y: 1.2 }, margin: { r: 50 } });
    }
  };

  async function runLoc() {
    $('#l-run').disabled = true;
    try {
      const o = await T.api('/api/localize', { seed: +$('#l-seed').value, perturb: +$('#l-pert').value, blackout_start: 46, blackout_len: +$('#l-bo').value,
        odo: $('#l-odo').value, trunk_density: +$('#l-dens').value });
      T.drawLocRun(o, { traj: 'l-traj', err: 'l-err', sig: 'l-sig', nees: 'l-nees' });
      const cols = [['ATE_rmse_m', 'ATE RMSE (m)', 3], ['final_err_m', 'Final error (m)', 3], ['RPE5_m', 'RPE 5-step (m)', 3], ['yaw_rmse_deg', 'Yaw RMSE (°)', 2],
        ['jumps', 'Pose jumps', 0], ['nees_violation_frac', 'NEES > χ² (%)', 1, 100], ['blackout_drift_m', 'Blackout drift (m)', 3], ['rejected_assoc', 'Rejected matches', 0], ['mean_r_inflate_m', 'mean r_inflate (m)', 3]];
      $('#l-table').innerHTML = '<tr><th>Estimator</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>' +
        Object.entries(o.methods).map(([k, v]) => `<tr class="${k === 'thicket' ? 'hl' : ''}"><td>${LOC_LAB[k]}</td>` + cols.map(c => `<td>${v.metrics[c[0]] === null ? '—' : T.f(v.metrics[c[0]] * (c[3] || 1), c[2])}</td>`).join('') + '</tr>').join('');
    } catch (e) { T.toast('Localization failed: ' + e.message, true); }
    $('#l-run').disabled = false;
  }
  $('#l-run').addEventListener('click', runLoc);
  let locDone = false;
  T.onView.loc = () => { if (!locDone) { locDone = true; runLoc(); } };

  // ============================== NAVIGATION ================================
  let VN = null, NR = null, fi = 0, playing = false, lastTs = 0;
  const MODE_COL = { goal: '#3ddc97', sense: '#5ab0ff', hover: '#f5b041', brake: '#f5b041', retreat: '#b48cff' };
  function ensureVN() {
    if (!VN) VN = new T.GLView($('#gl-nav'), { target: [12, 0, 1.5], dist: 22, az: -2.0, el: 0.75 });
    return VN;
  }
  function drawNavStatic() {
    const v = ensureVN(), o = NR;
    T.drawForest(v, o.scene, {});
    const tp = o.frames.map(f => f.p_true), ep = o.frames.map(f => f.p_est);
    const s1 = { P: [], C: [] }, s2 = { P: [], C: [] };
    T.Geo.polyline([o.scene.start, ...tp], [0.24, 0.86, 0.59, 0.9], s1);
    T.Geo.polyline([o.scene.start, ...ep], [0.35, 0.69, 1, 0.55], s2);
    T.drawSegs(v, 'path_true', s1); T.drawSegs(v, 'path_est', s2);
    // sensing maneuver locations
    const man = o.frames.filter(f => f.mode === 'sense').map(f => f.p_true);
    T.drawCloud(v, 'man', man, [0.35, 0.69, 1, 1], 10, {});
    const stops = o.frames.filter(f => ['hover', 'brake'].includes(f.mode)).map(f => f.p_true);
    T.drawCloud(v, 'stops', stops, [0.96, 0.69, 0.25, 1], 8, {});
    if (o.collision) T.drawCloud(v, 'coll', [o.frames[o.frames.length - 1].p_true], [1, 0.25, 0.35, 1], 26, {}); else v.clearLayer('coll');
    T.legend($('#n-legend'), [['#3ddc97', 'true path', 'line'], ['#5ab0ff', 'estimated path', 'line'], ['#3ddc97', 'chosen trajectory π★', 'line'],
      ['#5ab0ff', 'safe candidate (U ≤ ε)', 'line'], ['#ff6b8a', 'rejected candidate', 'line'], ['#5ab0ff', 'sensing maneuver', 'round'], ['#f5b041', 'hover / brake', 'round'],
      ['linear-gradient(90deg,#f5a142,#c45cff,#42d4f5)', 'posterior samples', 'round']]);
  }
  function drawFrame(i) {
    const o = NR, f = o.frames[i], v = ensureVN();
    fi = i; $('#n-t').value = i; $('#n-tlab').textContent = `t = ${f.t.toFixed(1)} s`;
    const cs = { P: [], C: [] };
    f.cands.forEach(c => T.Geo.polyline(c.pts, c.safe ? [0.35, 0.69, 1, 0.5] : [1, 0.42, 0.54, 0.45], cs));
    T.drawSegs(v, 'cands', cs, { transparent: true });
    const ch = { P: [], C: [] };
    if (f.chosen) T.Geo.polyline(f.chosen, [0.24, 0.86, 0.59, 1], ch);
    const u = T.Geo.uav(f.p_true, f.yaw, 1.1), fr = T.Geo.frustum(f.p_true, f.yaw, 2.6, Math.PI / 2, 70 * Math.PI / 180, [0.35, 0.69, 1, 0.5]);
    ch.P.push(...u.P, ...fr.P); ch.C.push(...u.C, ...fr.C);
    if (f.maneuver) { const mf = T.Geo.frustum(f.maneuver.pos, f.maneuver.yaw, 3.2, Math.PI / 2, 1.2, [0.35, 0.69, 1, 1]); ch.P.push(...mf.P); ch.C.push(...mf.C); }
    T.drawSegs(v, 'chosen', ch);
    T.drawCloud(v, 'obs', f.obs || [], [0.24, 0.86, 0.59, 1], 0.05, { world: true });
    T.drawCloud(v, 'hyp', f.hyp || [], k => T.sampleColor(f.hyp_m[k], 16, 0.7), 0.04, { world: true, transparent: true });
    if ($('#n-follow').checked) { v.target = [f.p_true[0] + 2, f.p_true[1], f.p_true[2] - 0.4]; v.dirty = true; }
    $('#n-hud').innerHTML = `<div class="row"><span>step</span><span>${f.step}</span></div>
      <div class="row"><span>mode</span><span class="mode-pill m-${f.mode}">${f.mode}</span></div>
      <div class="row"><span>U_best / ε</span><span>${T.f(f.U_best, 3)} / 0.10</span></div>
      <div class="row"><span>safe candidates</span><span>${f.n_safe}/42</span></div>
      <div class="row"><span>R = r_A + r_inflate</span><span>${T.f(f.R, 2)} m</span></div>
      <div class="row"><span>σ_xy</span><span>${T.f(f.sigma_xy, 3)} m</span></div>
      <div class="row"><span>clearance</span><span>${T.f(f.clearance, 2)} m</span></div>
      <div class="row"><span>hyp. groups</span><span>${f.n_groups}</span></div>
      ${f.maneuver ? `<div class="row"><span>maneuver</span><span>${f.maneuver.name}</span></div>` : ''}`;
    ['n-risk', 'n-clear', 'n-mode'].forEach(id => {
      const el = document.getElementById(id);
      if (el && el.layout) Plotly.relayout(el, { shapes: [...(el._baseShapes || []), { type: 'line', xref: 'x', yref: 'paper', x0: f.t, x1: f.t, y0: 0, y1: 1, line: { color: '#fff', width: 1 } }] });
    });
  }
  function drawNavCharts() {
    const o = NR, F = o.frames, t = F.map(f => f.t);
    const eps = [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.1, y1: 0.1, line: { color: '#ff6b8a', dash: 'dot', width: 1 } }];
    T.plot('n-risk', [{ type: 'scatter', mode: 'lines+markers', x: t, y: F.map(f => Math.max(f.U_best, 1e-3)), line: { color: '#cfe3db', width: 1 },
      marker: { color: F.map(f => MODE_COL[f.mode]), size: 6 }, name: 'U_best', hovertemplate: 't %{x}s U %{y:.3f}<extra></extra>' }],
    { shapes: eps, showlegend: false, yaxis: { type: 'log', title: { text: 'U_k' } }, margin: { t: 6, b: 30, l: 46 } });
    document.getElementById('n-risk')._baseShapes = eps;
    T.plot('n-clear', [
      { type: 'scatter', mode: 'lines', name: 'clearance', x: t, y: F.map(f => f.clearance), line: { color: '#3ddc97', width: 2 } },
      { type: 'scatter', mode: 'lines', name: 'R', x: t, y: F.map(f => f.R), line: { color: '#f5b041', dash: 'dash' } },
      { type: 'scatter', mode: 'lines', name: 'σ_xy', x: t, y: F.map(f => f.sigma_xy), line: { color: '#5ab0ff' } }],
    { yaxis: { title: { text: 'm' } }, margin: { t: 22, b: 30, l: 46 }, legend: { y: 1.25 } });
    T.plot('n-mode', [{ type: 'bar', x: t, y: F.map(() => 1), marker: { color: F.map(f => MODE_COL[f.mode]) }, text: F.map(f => f.mode), hovertemplate: 't %{x}s %{text}<extra></extra>' }],
      { showlegend: false, yaxis: { visible: false }, bargap: 0, margin: { t: 4, b: 26, l: 10, r: 10 } });
    const st = o.stage_ms;
    T.plot('n-stage', [{ type: 'bar', orientation: 'h', y: Object.keys(st), x: Object.values(st), marker: { color: ['#5ab0ff', '#3ddc97', '#b48cff', '#f5b041', '#42d4f5', '#ff6b8a'] } }],
      { margin: { t: 4, b: 24, l: 72 }, showlegend: false });
    ['n-risk', 'n-clear', 'n-mode'].forEach(id => document.getElementById(id).on('plotly_click', ev => {
      const x = ev.points[0].x; const k = F.findIndex(f => f.t >= x); if (k >= 0) drawFrame(k);
    }));
  }
  function drawOutcome() {
    const o = NR;
    const res = o.success ? ['SUCCESS', 'ok-t'] : o.collision ? ['COLLISION', 'bad-t'] : ['TIMEOUT / STOP', 'warn-t'];
    const voi = o.voi.length ? (o.voi.reduce((a, b) => a + b, 0) / o.voi.length) : null;
    const fn = o.crit_total ? o.crit_missed / o.crit_total : null;
    $('#n-outcome').innerHTML = `<div class="o big"><div><div class="l">${o.label}</div><div class="v ${res[1]}">${res[0]}</div></div><div class="mono muted">${o.time_s.toFixed(1)} s · ${o.dist.toFixed(1)} m</div></div>
      <div class="o"><div class="l">stops</div><div class="v">${o.stops}</div></div><div class="o"><div class="l">maneuvers</div><div class="v">${o.maneuvers}</div></div>
      <div class="o"><div class="l">view move</div><div class="v">${o.view_move.toFixed(1)} m</div></div>
      <div class="o"><div class="l">critical FN</div><div class="v">${T.f(fn, 3)}</div></div><div class="o"><div class="l">p95 step</div><div class="v">${o.p95_ms.toFixed(0)} ms</div></div>
      <div class="o"><div class="l">mean VOI</div><div class="v">${T.f(voi, 3)}</div></div>`;
    if (o.collision_info) {
      const c = o.collision_info;
      T.toast(`Collision with a ${(2 * c.r_mm).toFixed(1)} mm branch (${c.ever_detected ? 'detected earlier' : 'never detected'}).`);
    }
  }
  async function runNav() {
    $('#n-run').disabled = true; playing = false; $('#n-play').textContent = '▶';
    try {
      const { job } = await T.api('/api/navigate', { method: $('#n-method').value, seed: +$('#n-seed').value, stress: $('#n-stress').value,
        ablation: $('#n-abl').value, field_proxy: $('#n-field').checked });
      NR = await T.poll(job, $('#n-job'));
      $('#n-t').max = NR.frames.length - 1;
      drawNavStatic(); drawNavCharts(); drawOutcome(); drawFrame(0);
      playing = true; $('#n-play').textContent = '❚❚';
    } catch (e) { T.toast('Episode failed: ' + e.message, true); }
    $('#n-run').disabled = false;
  }
  $('#n-run').addEventListener('click', runNav);
  $('#n-t').addEventListener('input', e => { if (NR) drawFrame(+e.target.value); });
  $('#n-play').addEventListener('click', () => { if (!NR) return; playing = !playing; $('#n-play').textContent = playing ? '❚❚' : '▶'; if (playing && fi >= NR.frames.length - 1) fi = 0; });
  $('#n-method').addEventListener('change', () => { $('#n-abl').disabled = $('#n-method').value !== 'thicket'; });
  function anim(ts) {
    if (playing && NR && ts - lastTs > 500 / +$('#n-speed').value) {
      lastTs = ts;
      if (fi < NR.frames.length - 1) drawFrame(fi + 1); else { playing = false; $('#n-play').textContent = '▶'; }
    }
    requestAnimationFrame(anim);
  }
  requestAnimationFrame(anim);
  let navBooted = false;
  T.onView.nav = () => { ensureVN(); VN.dirty = true; if (!navBooted) { navBooted = true; runNav(); } };

  // =============================== TRAINING ================================
  function drawTrain(hist, val, meta) {
    const cols = ['#3ddc97', '#5ab0ff', '#b48cff'];
    const tr = [];
    (hist.train || []).forEach((h, e) => {
      if (!h.length) return;
      tr.push({ type: 'scatter', mode: 'lines', name: `member ${e + 1} train`, y: h, x: h.map((_, i) => i + 1), line: { color: cols[e], width: 2 } });
      tr.push({ type: 'scatter', mode: 'lines', name: `member ${e + 1} val`, y: hist.val[e], x: hist.val[e].map((_, i) => i + 1), line: { color: cols[e], width: 1.5, dash: 'dash' } });
    });
    T.plot('t-loss', tr, { xaxis: { title: { text: 'epoch' } }, yaxis: { title: { text: 'NLL (nats)' } }, legend: { y: 1.16 } });
    if (!val || !val.pit_hist) return;
    const dims = ['log ℓ', 'θ₁ (yaw dev.)', 'θ₂ (pitch dev.)'];
    T.plot('t-pit', val.pit_hist.map((h, d) => ({ type: 'bar', name: dims[d], x: h.map((_, i) => (i + 0.5) / 10), y: h, marker: { color: cols[d] }, opacity: 0.8 })),
      { barmode: 'group', shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.1, y1: 0.1, line: { dash: 'dot', color: '#fff', width: 1 } }], xaxis: { title: { text: 'PIT' } }, yaxis: { title: { text: 'fraction' } } });
    T.plot('t-cov', [{ type: 'bar', x: dims, y: val.coverage90, marker: { color: cols }, text: val.coverage90.map(v => (100 * v).toFixed(1) + '%'), textposition: 'outside' }],
      { shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0.9, y1: 0.9, line: { dash: 'dot', color: '#f5b041' } }], yaxis: { range: [0, 1.05], title: { text: 'empirical coverage' } }, showlegend: false });
    const s = val.scatter_len;
    T.plot('t-scatter', [{ type: 'scatter', mode: 'markers', x: s.true, y: s.pred, marker: { size: 4, color: '#3ddc97', opacity: 0.55 }, name: 'endpoints' },
      { type: 'scatter', mode: 'lines', x: [0, 3.2], y: [0, 3.2], line: { color: '#fff', dash: 'dot', width: 1 }, name: 'y = x' }],
    { xaxis: { title: { text: 'true hidden length (m)' } }, yaxis: { title: { text: 'predicted (m)' } }, showlegend: false });
    $('#t-card').innerHTML = `Ensemble members<b>${meta.E || 3}</b><br>Mixture components K<b>${meta.K || 3}</b><br>Parameters<b>${meta.params ? meta.params.toLocaleString() : '—'}</b><br>
      Training endpoints<b>${val.n_train ? val.n_train.toLocaleString() : '—'}</b><br>Validation endpoints<b>${val.n_val}</b><br>
      Median length error<b>${T.f(val.median_len_err_m, 3)} m</b><br>Median direction error<b>${T.f(val.median_dir_err_deg, 1)}°</b><br>Training time<b>${val.train_time_s ? val.train_time_s.toFixed(1) + ' s' : '—'}</b>
      <div class="arch">features(10): tangent, r_end, frag. length, bend, z, trunk dist, trunk alignment, base flag<br>MLP 10→96→96→96 (SiLU)<br>heads: π∈Δ³, μ∈ℝ³ˣ³, log σ∈ℝ³ˣ³<br>target y = (log ℓ, θ₁, θ₂) of the hidden chord<br>loss: mixture NLL · AdamW 3e-3 · cosine LR · bootstrap</div>`;
  }
  let trainBooted = false;
  T.onView.train = async () => {
    if (trainBooted) return; trainBooted = true;
    try { const m = await T.api('/api/model'); drawTrain(m.history, m.val, m); } catch (e) { T.toast(e.message, true); }
  };
  $('#t-run').addEventListener('click', async () => {
    $('#t-run').disabled = true;
    try {
      const { job } = await T.api('/api/train', { n_scenes: +$('#t-sc').value, epochs: +$('#t-ep').value, seed: +$('#t-seed').value });
      const res = await T.poll(job, $('#t-job'), j => {
        const h = { train: [[], [], []], val: [[], [], []] };
        (j.log || []).forEach(l => { h.train[l.member].push(l.train); h.val[l.member].push(l.val); });
        drawTrain(h, null, {});
      });
      const m = await T.api('/api/model');
      drawTrain(res.history, res.val, m);
      T.toast('Completion ensemble retrained and hot-swapped');
      T.refreshStatus();
    } catch (e) { T.toast('Training failed: ' + e.message, true); }
    $('#t-run').disabled = false;
  });
})();
