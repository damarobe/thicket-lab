/* THICKET Lab - minimal WebGL renderer (no dependencies).
 * Layers: point sprites (screen- or world-sized), line lists, lit triangle meshes.
 * Orbit camera with Z-up world. */
(function () {
  'use strict';

  const VS_PTS = `
  attribute vec3 aPos; attribute vec4 aCol; attribute float aSize;
  uniform mat4 uMVP; uniform mat4 uMV; uniform float uScale; uniform float uWorld;
  varying vec4 vCol;
  void main(){
    vec4 mv = uMV * vec4(aPos,1.0);
    gl_Position = uMVP * vec4(aPos,1.0);
    float s = uWorld > 0.5 ? aSize * uScale / max(-mv.z, 0.05) : aSize;
    gl_PointSize = clamp(s, 1.0, 256.0);
    vCol = aCol;
  }`;
  const FS_PTS = `
  precision mediump float; varying vec4 vCol; uniform float uRound; uniform float uSoft;
  void main(){
    vec2 c = gl_PointCoord*2.0-1.0; float r = dot(c,c);
    if(uRound>0.5 && r>1.0) discard;
    float a = vCol.a;
    if(uSoft>0.5) a *= smoothstep(1.0, 0.15, r);
    float shade = uRound>0.5 ? (1.0 - 0.28*r) : 1.0;
    gl_FragColor = vec4(vCol.rgb*shade, a);
  }`;
  const VS_LINE = `
  attribute vec3 aPos; attribute vec4 aCol; uniform mat4 uMVP; varying vec4 vCol;
  void main(){ gl_Position = uMVP*vec4(aPos,1.0); vCol=aCol; }`;
  const FS_LINE = `precision mediump float; varying vec4 vCol; void main(){ gl_FragColor=vCol; }`;
  const VS_MESH = `
  attribute vec3 aPos; attribute vec3 aNrm; attribute vec4 aCol;
  uniform mat4 uMVP; varying vec3 vN; varying vec4 vCol; varying vec3 vP;
  void main(){ gl_Position=uMVP*vec4(aPos,1.0); vN=aNrm; vCol=aCol; vP=aPos; }`;
  const FS_MESH = `
  precision mediump float; varying vec3 vN; varying vec4 vCol; varying vec3 vP; uniform vec3 uLight;
  void main(){
    float d = max(dot(normalize(vN), normalize(uLight)), 0.0);
    float rim = 0.25*pow(1.0-abs(normalize(vN).z),2.0);
    vec3 c = vCol.rgb*(0.38+0.62*d) + rim*vec3(0.15,0.22,0.2);
    float fog = clamp((vP.z)*0.0, 0.0, 1.0);
    gl_FragColor=vec4(c, vCol.a);
  }`;

  function compile(gl, vs, fs) {
    const p = gl.createProgram();
    [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(([t, src]) => {
      const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    });
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  // ---- tiny mat4 ---------------------------------------------------------
  const M4 = {
    persp(fovy, asp, n, f) {
      const t = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
      o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f); return o;
    },
    lookAt(e, c, u) {
      let z = norm(sub(e, c)), x = norm(cross(u, z)), y = cross(z, x), o = new Float32Array(16);
      o[0] = x[0]; o[4] = x[1]; o[8] = x[2]; o[12] = -dot(x, e);
      o[1] = y[0]; o[5] = y[1]; o[9] = y[2]; o[13] = -dot(y, e);
      o[2] = z[0]; o[6] = z[1]; o[10] = z[2]; o[14] = -dot(z, e); o[15] = 1; return o;
    },
    mul(a, b) {
      const o = new Float32Array(16);
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + j] * b[i * 4 + k]; o[i * 4 + j] = s;
      }
      return o;
    }
  };
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

  // ---- colour helpers ----------------------------------------------------
  function hex(h, a = 1) {
    const v = parseInt(h.replace('#', ''), 16);
    return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255, a];
  }
  function hsl(h, s, l, a = 1) {
    const k = n => (n + h / 30) % 12, A = s * Math.min(l, 1 - l);
    const f = n => l - A * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)));
    return [f(0), f(8), f(4), a];
  }

  class GLView {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      const gl = canvas.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: false });
      if (!gl) throw new Error('WebGL not available');
      this.gl = gl;
      this.pPts = compile(gl, VS_PTS, FS_PTS);
      this.pLine = compile(gl, VS_LINE, FS_LINE);
      this.pMesh = compile(gl, VS_MESH, FS_MESH);
      this.layers = new Map();
      this.target = opts.target || [8, 0, 2];
      this.dist = opts.dist || 18; this.az = opts.az ?? -2.2; this.el = opts.el ?? 0.55;
      this.home = { target: [...this.target], dist: this.dist, az: this.az, el: this.el };
      this.bg = opts.bg || [0.035, 0.06, 0.055, 1];
      this.dirty = true;
      this._bind();
      this._resize();
      new ResizeObserver(() => this._resize()).observe(canvas);
      const loop = () => { if (this.dirty) { this._draw(); this.dirty = false; } requestAnimationFrame(loop); };
      requestAnimationFrame(loop);
    }

    _resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
      if (!w || !h) return;
      this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
      this.dpr = dpr; this.dirty = true;
    }

    _bind() {
      const c = this.canvas; let drag = null;
      c.addEventListener('contextmenu', e => e.preventDefault());
      c.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY, b: e.button, s: e.shiftKey }; c.setPointerCapture(e.pointerId); });
      c.addEventListener('pointerup', e => { drag = null; });
      c.addEventListener('pointermove', e => {
        if (!drag) return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
        if (drag.b === 2 || drag.s) {
          const s = this.dist * 0.0016;
          const f = [-Math.cos(this.az), -Math.sin(this.az)], r = [-Math.sin(this.az), Math.cos(this.az)];
          this.target[0] += (f[0] * dy - r[0] * dx) * s;
          this.target[1] += (f[1] * dy - r[1] * dx) * s;
        } else {
          this.az -= dx * 0.006; this.el = Math.max(-0.2, Math.min(1.5, this.el + dy * 0.005));
        }
        this.dirty = true;
      });
      c.addEventListener('wheel', e => { e.preventDefault(); this.dist *= Math.exp(e.deltaY * 0.0012); this.dist = Math.max(1.5, Math.min(90, this.dist)); this.dirty = true; }, { passive: false });
      c.addEventListener('dblclick', () => this.reset());
    }

    reset() { Object.assign(this, JSON.parse(JSON.stringify(this.home))); this.dirty = true; }
    setHome(target, dist, az, el) { this.home = { target, dist, az: az ?? this.az, el: el ?? this.el }; this.reset(); }

    _buf(data) { const gl = this.gl, b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); return b; }

    clearLayer(name) {
      const L = this.layers.get(name);
      if (L) { Object.values(L.bufs).forEach(b => this.gl.deleteBuffer(b)); this.layers.delete(name); this.dirty = true; }
    }
    clearAll() { [...this.layers.keys()].forEach(k => this.clearLayer(k)); }
    setVisible(name, v) { const L = this.layers.get(name); if (L) { L.visible = v; this.dirty = true; } }

    /** points: Float32Array xyz, colors Float32Array rgba, sizes Float32Array or number */
    points(name, pos, col, size = 3, opts = {}) {
      this.clearLayer(name);
      const n = pos.length / 3; if (!n) return;
      const sz = typeof size === 'number' ? new Float32Array(n).fill(size) : size;
      this.layers.set(name, {
        type: 'pts', n, visible: opts.visible ?? true, world: !!opts.world, round: opts.round ?? true,
        soft: !!opts.soft, transparent: opts.transparent ?? false, order: opts.order ?? 0,
        bufs: { p: this._buf(pos), c: this._buf(col), s: this._buf(sz) }
      });
      this.dirty = true;
    }
    lines(name, pos, col, opts = {}) {
      this.clearLayer(name);
      const n = pos.length / 3; if (!n) return;
      this.layers.set(name, { type: 'lines', n, visible: opts.visible ?? true, transparent: opts.transparent ?? false,
        order: opts.order ?? 0, bufs: { p: this._buf(pos), c: this._buf(col) } });
      this.dirty = true;
    }
    mesh(name, pos, nrm, col, opts = {}) {
      this.clearLayer(name);
      const n = pos.length / 3; if (!n) return;
      this.layers.set(name, { type: 'mesh', n, visible: opts.visible ?? true, transparent: opts.transparent ?? false,
        order: opts.order ?? 0, bufs: { p: this._buf(pos), nm: this._buf(nrm), c: this._buf(col) } });
      this.dirty = true;
    }

    _attr(prog, name, buf, size) {
      const gl = this.gl, loc = gl.getAttribLocation(prog, name);
      if (loc < 0) return; gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
    }

    _draw() {
      const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
      if (!W || !H) return;
      gl.viewport(0, 0, W, H);
      gl.clearColor(...this.bg); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      const eye = [this.target[0] + this.dist * Math.cos(this.el) * Math.cos(this.az),
        this.target[1] + this.dist * Math.cos(this.el) * Math.sin(this.az),
        this.target[2] + this.dist * Math.sin(this.el)];
      const P = M4.persp(0.85, W / H, 0.05, 300), V = M4.lookAt(eye, this.target, [0, 0, 1]);
      const MVP = M4.mul(P, V);
      const scale = H / (2 * Math.tan(0.85 / 2));
      const L = [...this.layers.values()].filter(l => l.visible).sort((a, b) => (a.transparent - b.transparent) || (a.order - b.order));
      for (const l of L) {
        gl.depthMask(!l.transparent);
        if (l.type === 'pts') {
          gl.useProgram(this.pPts);
          gl.uniformMatrix4fv(gl.getUniformLocation(this.pPts, 'uMVP'), false, MVP);
          gl.uniformMatrix4fv(gl.getUniformLocation(this.pPts, 'uMV'), false, V);
          gl.uniform1f(gl.getUniformLocation(this.pPts, 'uScale'), scale);
          gl.uniform1f(gl.getUniformLocation(this.pPts, 'uWorld'), l.world ? 1 : 0);
          gl.uniform1f(gl.getUniformLocation(this.pPts, 'uRound'), l.round ? 1 : 0);
          gl.uniform1f(gl.getUniformLocation(this.pPts, 'uSoft'), l.soft ? 1 : 0);
          this._attr(this.pPts, 'aPos', l.bufs.p, 3); this._attr(this.pPts, 'aCol', l.bufs.c, 4); this._attr(this.pPts, 'aSize', l.bufs.s, 1);
          gl.drawArrays(gl.POINTS, 0, l.n);
        } else if (l.type === 'lines') {
          gl.useProgram(this.pLine);
          gl.uniformMatrix4fv(gl.getUniformLocation(this.pLine, 'uMVP'), false, MVP);
          this._attr(this.pLine, 'aPos', l.bufs.p, 3); this._attr(this.pLine, 'aCol', l.bufs.c, 4);
          gl.drawArrays(gl.LINES, 0, l.n);
        } else {
          gl.useProgram(this.pMesh);
          gl.uniformMatrix4fv(gl.getUniformLocation(this.pMesh, 'uMVP'), false, MVP);
          gl.uniform3f(gl.getUniformLocation(this.pMesh, 'uLight'), 0.4, -0.5, 0.8);
          this._attr(this.pMesh, 'aPos', l.bufs.p, 3); this._attr(this.pMesh, 'aNrm', l.bufs.nm, 3); this._attr(this.pMesh, 'aCol', l.bufs.c, 4);
          gl.drawArrays(gl.TRIANGLES, 0, l.n);
        }
        // disable attribs
        for (let i = 0; i < 4; i++) gl.disableVertexAttribArray(i);
      }
      gl.depthMask(true);
    }

    /** Render one frame now and return a data URL (for export). */
    snapshot() { this._draw(); return this.canvas.toDataURL('image/png'); }
  }

  // ---- geometry builders ---------------------------------------------------
  const Geo = {
    cylinders(list, color, seg = 14) {          // list of [x,y,r,h]
      const P = [], N = [], C = [];
      for (const [x, y, r, h] of list) {
        for (let i = 0; i < seg; i++) {
          const a0 = i / seg * 2 * Math.PI, a1 = (i + 1) / seg * 2 * Math.PI;
          const c0 = Math.cos(a0), s0 = Math.sin(a0), c1 = Math.cos(a1), s1 = Math.sin(a1);
          const q = [[x + r * c0, y + r * s0, 0], [x + r * c1, y + r * s1, 0], [x + r * c1, y + r * s1, h], [x + r * c0, y + r * s0, h]];
          const n0 = [c0, s0, 0], n1 = [c1, s1, 0];
          [[0, n0], [1, n1], [2, n1], [0, n0], [2, n1], [3, n0]].forEach(([k, n]) => { P.push(...q[k]); N.push(...n); C.push(...color); });
        }
      }
      return [new Float32Array(P), new Float32Array(N), new Float32Array(C)];
    },
    grid(x0, x1, y0, y1, step, color) {
      const P = [], C = [];
      for (let x = Math.ceil(x0 / step) * step; x <= x1 + 1e-6; x += step) { P.push(x, y0, 0, x, y1, 0); C.push(...color, ...color); }
      for (let y = Math.ceil(y0 / step) * step; y <= y1 + 1e-6; y += step) { P.push(x0, y, 0, x1, y, 0); C.push(...color, ...color); }
      return [new Float32Array(P), new Float32Array(C)];
    },
    polyline(pts, color, out) {                    // append segment list of a polyline
      for (let i = 0; i + 1 < pts.length; i++) { out.P.push(...pts[i], ...pts[i + 1]); out.C.push(...color, ...color); }
    },
    frustum(cam, yaw, range, fh, fv, color) {
      const out = { P: [], C: [] };
      const cs = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => {
        const az = yaw + a * fh / 2, el = b * fv / 2;
        return [cam[0] + range * Math.cos(az) * Math.cos(el), cam[1] + range * Math.sin(az) * Math.cos(el), cam[2] + range * Math.sin(el)];
      });
      cs.forEach((c, i) => { out.P.push(...cam, ...c, ...c, ...cs[(i + 1) % 4]); out.C.push(...color, ...color, ...color, ...color); });
      return out;
    },
    uav(p, yaw, scale = 1) {                      // small quadrotor glyph as lines
      const out = { P: [], C: [] }, s = 0.22 * scale, col = [0.95, 0.97, 1, 1];
      const arms = [Math.PI / 4, 3 * Math.PI / 4, 5 * Math.PI / 4, 7 * Math.PI / 4];
      for (const a of arms) {
        const e = [p[0] + s * Math.cos(yaw + a), p[1] + s * Math.sin(yaw + a), p[2]];
        out.P.push(...p, ...e); out.C.push(...col, ...col);
        for (let i = 0; i < 10; i++) {
          const b0 = i / 10 * 2 * Math.PI, b1 = (i + 1) / 10 * 2 * Math.PI, r = s * 0.45;
          out.P.push(e[0] + r * Math.cos(b0), e[1] + r * Math.sin(b0), e[2], e[0] + r * Math.cos(b1), e[1] + r * Math.sin(b1), e[2]);
          out.C.push(0.35, 0.85, 1, 1, 0.35, 0.85, 1, 1);
        }
      }
      const h = [p[0] + 0.5 * scale * Math.cos(yaw), p[1] + 0.5 * scale * Math.sin(yaw), p[2]];
      out.P.push(...p, ...h); out.C.push(1, 0.75, 0.25, 1, 1, 0.75, 0.25, 1);
      return out;
    }
  };

  window.THK = window.THK || {};
  Object.assign(window.THK, { GLView, Geo, hex, hsl });
})();
