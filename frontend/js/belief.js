/* THICKET Lab - Forest Belief (stages 1-3) and Counterfactual Active Perception (stage 5) */
(function () {
  'use strict';
  const T = window.THK, $ = T.$;
  let V = null, VA = null, S = null, sliceMode = 'ptilde', lastActive = null;

  function req() {
    return {
      seed: +$('#b-seed').value, trunk_density: +$('#b-dens').value, foliage_scale: +$('#b-fol').value,
      radius_scale: +$('#b-rad').value, understory: +$('#b-und').value, species: $('#b-sp').value,
      cam_x: +$('#b-x').value, cam_y: +$('#b-y').value, cam_z: 2.0, yaw_deg: +$('#b-yaw').value,
      n_views: +$('#b-nv').value, method: $('#b-method').value, M: +$('#b-M').value, hole_rate: +$('#b-hole').value,
    };
  }

  function ensureV() {
    if (!V) V = new T.GLView($('#gl-belief'), { target: [5.5, 0, 1.8], dist: 12, az: -2.5, el: 0.5 });
    return V;
  }

  function frustumSegs(cam, yawDeg, color) {
    const fr = T.Geo.frustum(cam, yawDeg * Math.PI / 180, 3.0, Math.PI / 2, 70 * Math.PI / 180, color);
    const u = T.Geo.uav(cam, yawDeg * Math.PI / 180, 1);
    return { P: fr.P.concat(u.P), C: fr.C.concat(u.C) };
  }

  function drawBelief() {
    const v = ensureV();
    T.drawForest(v, S.scene, { state: S.state });
    T.drawCloud(v, 'obs', S.obs, [0.24, 0.86, 0.59, 1], 0.055, { world: true });
    T.drawCloud(v, 'hyp', S.hyp, i => T.sampleColor(S.hyp_m[i], S.M, 0.8), 0.045, { world: true, transparent: true, order: 1 });
    const unk = S.unknown;
    if (unk.length) {
      const n = unk.length, p = new Float32Array(n * 3), c = new Float32Array(n * 4);
      unk.forEach((q, i) => { p.set(q, i * 3); c.set([0.62, 0.66, 0.72, 0.06], i * 4); });
      v.points('unk', p, c, 0.19, { world: true, round: false, transparent: true, order: 2 });
    } else v.clearLayer('unk');
    T.drawCloud(v, 'occv', S.occupied, [0.35, 0.62, 0.38, 0.25], 0.18, { world: true, round: false, transparent: true, order: 2, visible: false });
    // endpoints: confident MDN completions vs "no confident completion"; bridges as segments
    const ends = [], endc = [], br = { P: [], C: [] };
    S.groups.forEach(g => {
      if (g.kind === 'mdn') { ends.push(g.end); endc.push(g.is_base ? [0.35, 0.69, 1, 1] : [1, 0.82, 0.3, 1]); }
      else if (g.kind === 'no-confident-completion') { ends.push(g.end); endc.push([1, 0.42, 0.54, 1]); }
      else if (g.kind === 'bridge') { br.P.push(...g.end, ...g.to); br.C.push(1, 1, 1, 0.9, 1, 1, 1, 0.9); }
    });
    T.drawCloud(v, 'ends', ends, i => endc[i], 9, {});
    T.drawSegs(v, 'bridges', br);
    T.drawSegs(v, 'fr', frustumSegs(S.cam, S.yaw, [0.35, 0.69, 1, 0.8]));
    T.legend($('#b-legend'), [
      ['#3ddc97', 'detected / observed', 'round'], ['#f5b041', 'visible but missed (thin)', 'round'], ['#ff6b8a', 'occluded', 'round'],
      ['#55706a', 'outside FOV', 'round'], ['linear-gradient(90deg,#f5a142,#c45cff,#42d4f5)', 'posterior samples G⁽ᵐ⁾', 'round'],
      ['#9ea8b8', 'unknown space (m_seen = 0)'], ['#ffd24d', 'dangling endpoint (outer)', 'round'], ['#5ab0ff', 'dangling endpoint (base)', 'round'],
      ['#ff6b8a', 'no confident completion', 'round'],
    ]);
    if (!$('#b-layers').children.length) {
      T.layerToggles($('#b-layers'), v, [['gt', 'Ground-truth branches', true], ['obs', 'Observed fragments', true], ['hyp', 'Posterior hypotheses', true],
        ['ends,bridges', 'Endpoints & bridges', true], ['unk', 'Unknown voxels', true], ['occv', 'Occupied voxels', false], ['foliage', 'Foliage', true],
        ['trunks', 'Trunks', true], ['fr', 'Sensor frustum', true], ['grid,sg', 'Grid & start/goal', true]]);
    }
    $('#b-layers').applyAll && $('#b-layers').applyAll();
    $('#b-info').innerHTML = `${S.method} · ${S.counts.observed} obs pts · ${S.counts.hyp_points} hypothesis pts · M = ${S.M} · ${S.elapsed_ms.toFixed(0)} ms`;
    drawMetrics(); drawSlice(); drawUnc(); drawCounts();
  }

  function drawMetrics() {
    const m = S.metrics || {}, P = T.paper ? T.paper.perception[$('#b-method').value] : {};
    const rows = [['mIoU', 'mIoU', 3], ['Thin recall', 'thin_recall', 3], ['Skeleton F₁', 'skel_F1', 3], ['Edge F₁', 'edge_F1', 3],
      ['3D CD (cm)', 'CD_cm', 2], ['Coverage', 'coverage', 3], ['Precision', 'precision', 3]];
    let h = rows.map(([l, k, d]) => `<div class="metric"><div class="m-l">${l}</div><div class="m-v">${T.f(m[k], d)}</div><div class="m-p">${P && P[k] != null ? 'paper ' + T.f(P[k], d) : '&nbsp;'}</div></div>`).join('');
    const fn = m.crit_total ? m.crit_missed / m.crit_total : null;
    h += `<div class="metric"><div class="m-l">Critical FN</div><div class="m-v">${fn === null ? '—' : T.f(fn, 3)}</div><div class="m-p">${m.crit_missed ?? 0}/${m.crit_total ?? 0} corridor edges</div></div>`;
    $('#b-metrics').innerHTML = h;
  }

  function drawSlice() {
    const s = S.slice, z = s[sliceMode];
    const isU = sliceMode === 'unknown';
    T.plot('b-slice', [{ type: 'heatmap', x: s.x, y: s.y, z, zmin: 0, zmax: 1, colorscale: isU ? [[0, '#0a1412'], [1, '#7b8696']] :
      [[0, '#06100e'], [0.08, '#0f3b31'], [0.3, '#1f7f5f'], [0.6, '#f5b041'], [1, '#ff6b8a']], colorbar: { thickness: 8, len: 0.9, tickfont: { size: 9 } },
      hovertemplate: 'x %{x:.1f} y %{y:.1f}<br>%{z:.2f}<extra></extra>' },
      { type: 'scatter', mode: 'markers', x: [S.cam[0]], y: [S.cam[1]], marker: { symbol: 'triangle-right', size: 12, color: '#5ab0ff', line: { color: '#fff', width: 1 } }, hoverinfo: 'skip' },
      (() => { const tk = S.scene.trunks.filter(t => t[0] >= s.x[0] && t[0] <= s.x[s.x.length - 1] && t[1] >= s.y[0] && t[1] <= s.y[s.y.length - 1]);
        return { type: 'scatter', mode: 'markers', x: tk.map(t => t[0]), y: tk.map(t => t[1]), marker: { size: tk.map(t => 4 + 40 * t[2]), color: '#6d5038', line: { color: '#a07a58', width: 1 } }, hoverinfo: 'skip' }; })()],
      { margin: { l: 34, r: 6, t: 4, b: 28 }, showlegend: false, xaxis: { range: [s.x[0], s.x[s.x.length - 1]], title: { text: 'x (m)' }, constrain: 'domain' },
        yaxis: { range: [s.y[0], s.y[s.y.length - 1]], title: { text: 'y (m)' } } });
  }

  function drawUnc() {
    const u = S.uncertainty || [];
    const grp = (f, name, color, sym) => ({ type: 'scatter', mode: 'markers', name, x: u.filter(f).map(q => q.alea), y: u.filter(f).map(q => Math.max(q.epi, 1e-5)),
      marker: { color, size: 7, symbol: sym, line: { width: 0.5, color: '#000' } } });
    T.plot('b-unc', [grp(q => q.confident && !q.is_base, 'outer end', '#ffd24d', 'circle'), grp(q => q.confident && q.is_base, 'base end', '#5ab0ff', 'circle'),
      grp(q => !q.confident, 'no confident completion', '#ff6b8a', 'x')],
    { margin: { l: 44, r: 6, t: 26, b: 32 }, xaxis: { type: 'log', title: { text: 'aleatoric var' } }, yaxis: { type: 'log', title: { text: 'epistemic var' } }, legend: { y: 1.2 } });
  }

  function drawCounts() {
    const c = S.counts;
    $('#b-counts').innerHTML = [['MDN groups', c.groups], ['Bridges', c.bridges], ['No-confident', c.no_confident], ['Hyp. points', c.hyp_points],
      ['Unknown voxels', c.unknown_voxels], ['Free voxels', c.free_voxels]].map(([a, b]) => `<div>${a}<b>${b}</b></div>`).join('');
  }

  async function run() {
    $('#b-busy').classList.add('on');
    try {
      S = await T.api('/api/scene', req());
      T.lastScene = S; lastActive = null;
      drawBelief();
      if (!T._heroDone) { T.drawHero(S); T._heroDone = true; }
      $('#a-exec').disabled = true; $('#a-ent').innerHTML = '';
    } catch (e) { T.toast('Scene failed: ' + e.message, true); }
    $('#b-busy').classList.remove('on');
  }

  T.bootBelief = () => run();
  $('#b-run').addEventListener('click', run);
  T.$$('#b-slice-mode button').forEach(b => b.addEventListener('click', () => {
    T.$$('#b-slice-mode button').forEach(x => x.classList.toggle('on', x === b)); sliceMode = b.dataset.k; if (S) drawSlice();
  }));
  T.onView.belief = () => { ensureV(); V.dirty = true; };

  // ======================= ACTIVE PERCEPTION =============================
  function ensureVA() {
    if (!VA) VA = new T.GLView($('#gl-active'), { target: [5, 0, 1.8], dist: 10.5, az: -2.0, el: 0.75 });
    return VA;
  }
  function drawActiveBase() {
    const v = ensureVA(), Sc = T.lastScene;
    if (!Sc) return;
    T.drawForest(v, Sc.scene, {});
    v.setVisible('foliage', true);
    T.drawCloud(v, 'obs', Sc.obs, [0.24, 0.86, 0.59, 1], 0.055, { world: true });
    T.drawCloud(v, 'hyp', Sc.hyp, i => T.sampleColor(Sc.hyp_m[i], Sc.M, 0.25), 0.035, { world: true, transparent: true, order: 1 });
    T.drawSegs(v, 'fr', frustumSegs(Sc.cam, Sc.yaw, [0.35, 0.69, 1, 0.8]));
    T.legend($('#a-legend'), [['#3ddc97', 'observed', 'round'], ['#f5b041', 'corridor 𝒞 (reachable tube)'],
      ['linear-gradient(90deg,#f5a142,#c45cff,#42d4f5)', 'collision-critical hypotheses G_𝒞', 'round'], ['#3ddc97', 'best maneuver a★', 'line'],
      ['#5ab0ff', 'feasible candidate', 'line'], ['#ff6b8a', 'infeasible (risk > ε)', 'line']]);
  }
  T.onView.active = () => {
    ensureVA(); VA.dirty = true;
    if (!T.lastScene) { T.toast('Generate a scene in Forest Belief first'); return; }
    if (!lastActive) drawActiveBase();
  };

  function drawActive(A) {
    const v = ensureVA();
    // corridor tube: centre line + ring points
    const segs = { P: [], C: [] };
    T.Geo.polyline(A.corridor, [0.96, 0.69, 0.25, 1], segs);
    T.drawSegs(v, 'corr', segs);
    const ring = [];
    A.corridor.forEach(c => { for (let k = 0; k < 12; k++) { const a = k / 12 * 2 * Math.PI; ring.push([c[0], c[1] + A.R * Math.cos(a), c[2] + A.R * Math.sin(a)]); } });
    T.drawCloud(v, 'corr_ring', ring, [0.96, 0.69, 0.25, 0.35], 3, { transparent: true });
    T.drawCloud(v, 'crit', A.crit_pts, i => T.sampleColor(A.crit_m[i], 16, 0.95), 0.06, { world: true, order: 2 });
    const cs = { P: [], C: [] };
    const best = A.best ? A.best.name : null;
    A.scored.forEach(s => {
      const col = s.name === best ? [0.24, 0.86, 0.59, 1] : s.feasible ? [0.35, 0.69, 1, 0.55] : [1, 0.42, 0.54, 0.6];
      const fr = T.Geo.frustum(s.pos, s.yaw, s.name === best ? 3.2 : 1.6, Math.PI / 2, 70 * Math.PI / 180, col);
      const u = T.Geo.uav(s.pos, s.yaw, 0.8);
      cs.P.push(...fr.P, ...u.P); cs.C.push(...fr.C, ...u.C.map((x, i) => (i % 4 === 3 ? x : col[i % 4])));
    });
    T.drawSegs(v, 'cands', cs);
    // charts
    const names = A.scored.map(s => s.name);
    T.plot('a-bars', [
      { type: 'bar', name: 'ÎG_𝒞', x: names, y: A.scored.map(s => s.IG), marker: { color: '#3ddc97' } },
      { type: 'bar', name: '−η_d d', x: names, y: A.scored.map(s => -0.12 * s.dist), marker: { color: '#5ab0ff' } },
      { type: 'bar', name: '−η_e E', x: names, y: A.scored.map(s => -0.05 * s.energy), marker: { color: '#b48cff' } },
      { type: 'bar', name: '−η_r Risk', x: names, y: A.scored.map(s => -2 * s.risk), marker: { color: '#ff6b8a' } },
      { type: 'scatter', mode: 'markers', name: 'Q_view', x: names, y: A.scored.map(s => s.Q), marker: { symbol: 'diamond', size: 10, color: '#fff' } },
    ], { barmode: 'relative', margin: { b: 70, t: 46 }, yaxis: { title: { text: 'score' } }, xaxis: { tickangle: -30 }, legend: { y: 1.28 } });
    const sorted = [...A.scored].sort((a, b) => b.Q - a.Q);
    $('#a-table').innerHTML = '<tr><th>Maneuver</th><th>ÎG</th><th>Risk</th><th>Q</th><th>OK</th></tr>' +
      sorted.map(s => `<tr class="${s.name === best ? 'hl' : ''}"><td>${s.name}</td><td>${T.f(s.IG, 3)}</td><td>${T.f(s.risk, 3)}</td><td>${T.f(s.Q, 3)}</td><td>${s.feasible ? '✓' : '✗'}</td></tr>`).join('');
    const g = A.critical_groups;
    T.plot('a-groups', [{ type: 'bar', name: 'q_g = P(intersects 𝒞)', x: g.map(x => 'g' + x.group), y: g.map(x => x.q), marker: { color: '#f5b041' } },
      { type: 'bar', name: 'H_b(q_g) bits', x: g.map(x => 'g' + x.group), y: g.map(x => x.H), marker: { color: '#3ddc97' } }],
    { barmode: 'group', margin: { t: 40, b: 34 }, yaxis: { range: [0, 1.05] }, legend: { y: 1.22 } });
    $('#a-ent').innerHTML = `<div class="ent"><div class="muted">Corridor entropy Σ H_b(q_g)</div><div class="big">${T.f(A.H_corridor, 2)} bits</div><div class="muted">${g.length} collision-critical groups · best: <b>${best || 'none feasible'}</b></div></div>`;
  }

  async function evalActive(execute) {
    if (!T.lastScene) { T.toast('Generate a scene in Forest Belief first', true); return; }
    $('#a-busy').classList.add('on');
    try {
      const A = await T.api('/api/active', { id: T.lastScene.id, corridor_lateral: +$('#a-lat').value, corridor_length: +$('#a-len').value, execute, choice: null });
      if (!execute) { drawActiveBase(); drawActive(A); lastActive = A; $('#a-exec').disabled = !A.best; }
      else {
        drawActive(A);
        T.drawCloud(VA, 'obs', A.obs, [0.24, 0.86, 0.59, 1], 0.055, { world: true });
        T.drawCloud(VA, 'hyp', A.hyp, i => T.sampleColor(A.hyp_m[i], 16, 0.25), 0.035, { world: true, transparent: true, order: 1 });
        T.drawSegs(VA, 'fr', frustumSegs(A.new_view, A.new_yaw * 180 / Math.PI, [0.24, 0.86, 0.59, 0.9]));
        const m0 = T.lastScene.metrics || {}, m1 = A.metrics_after || {};
        const fn0 = m0.crit_total ? m0.crit_missed / m0.crit_total : null, fn1 = m1.crit_total ? m1.crit_missed / m1.crit_total : null;
        $('#a-ent').innerHTML = `<div class="ent"><div class="muted">Executed <b>${A.executed.name}</b> · ${A.n_detected_new} new detections</div>
          <div class="big">${T.f(A.H_corridor, 2)} <span class="arrow">→</span> ${T.f(A.H_after, 2)} bits</div>
          <div class="muted">corridor entropy reduction ${A.H_corridor > 0 ? T.pct(1 - A.H_after / A.H_corridor, 0) : '—'}</div></div>
          <div class="ent"><div class="muted">Thin recall ${T.f(m0.thin_recall, 3)} → <b>${T.f(m1.thin_recall, 3)}</b><br>Coverage ${T.f(m0.coverage, 3)} → <b>${T.f(m1.coverage, 3)}</b><br>Critical FN ${T.f(fn0, 3)} → <b>${T.f(fn1, 3)}</b></div></div>`;
        $('#a-exec').disabled = true;
        // reflect the new belief in the Forest Belief view as well
        T.lastScene.obs = A.obs; T.lastScene.hyp = A.hyp; T.lastScene.hyp_m = A.hyp_m; T.lastScene.metrics = A.metrics_after;
      }
    } catch (e) { T.toast('Active perception failed: ' + e.message, true); }
    $('#a-busy').classList.remove('on');
  }
  $('#a-eval').addEventListener('click', () => evalActive(false));
  $('#a-exec').addEventListener('click', () => evalActive(true));
})();
