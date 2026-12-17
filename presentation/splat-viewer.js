// Live Gaussian-splat viewer for the slide «Das Ergebnis».
//
// Data: media/splats.js (window.SPLATS), written by
//   python -m pgm.export_splats viewer data/bread/splats/splats.ply \
//       --cameras data/bread/cameras_colmap.json --out presentation/media/splats.js
// Rendering as in pgm/export_splats.py's viewer.html: EWA projection of each splat's 3D covariance
// in the vertex shader, screen-space ellipses blended back to front after a CPU depth sort.
// Without the data file or WebGL2 the screenshot in #splat-viewer stays.
//
// Mouse: drag rotates, right-drag or shift-drag pans, wheel zooms, double-click resets.
// The canvas never takes keyboard focus, so the arrow keys keep changing slides.
(function () {
  const box = document.getElementById("splat-viewer");
  const S = window.SPLATS;
  if (!box) return;
  if (!S) { console.warn("splat-viewer: media/splats.js not found, showing the screenshot"); return; }

  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false });
  if (!gl) { console.warn("splat-viewer: WebGL2 not available, showing the screenshot"); return; }

  const META = S.meta, N = META.n;
  const bytes = s => { const b = atob(s), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return u.buffer; };
  const DATA = new Float32Array(bytes(S.poscov));   // per splat: x y z, xx xy xz, yy yz, zz
  const RGBA = new Uint8Array(bytes(S.rgba));

  const hint = document.createElement("div");
  hint.className = "splat-hint";
  hint.textContent = "ziehen: drehen · scrollen: zoomen · Doppelklick: zurück";
  box.replaceChildren(canvas, hint);
  box.classList.add("live");

  const VS = `#version 300 es
precision highp float;
in vec2 corner;
in vec3 center; in vec3 covA; in vec3 covB; in vec4 color;
uniform mat4 view; uniform float focal; uniform vec2 viewport;
out vec4 vColor; out vec2 vPos;
void main() {
  vec4 cam = view * vec4(center, 1.0);
  float z = cam.z;
  if (z < 10.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }   // near plane, mm (as pgm.splats.render)
  mat3 S = mat3(covA.x, covA.y, covA.z, covA.y, covB.x, covB.y, covA.z, covB.y, covB.z);
  vec2 lim = 0.65 * viewport / focal;                                  // clamped Jacobian, as pgm.splats.project
  vec2 t = clamp(cam.xy / z, -lim, lim);
  mat3 J = mat3(focal / z, 0.0, 0.0, 0.0, focal / z, 0.0, -focal * t.x / z, -focal * t.y / z, 0.0);
  mat3 M = J * mat3(view);
  mat3 C = M * S * transpose(M);
  float a = C[0][0] + 0.3, b = C[0][1], c = C[1][1] + 0.3;
  float mid = 0.5 * (a + c), rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) > 1e-6 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 v2 = vec2(-v1.y, v1.x);
  float k = sqrt(2.0 * log(max(255.0 * color.a, 1.0)));               // ellipse where alpha drops to 1/255
  if (k * sqrt(l1) > 4.0 * max(viewport.x, viewport.y)) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  vec2 px = focal * cam.xy / z + 0.5 * viewport + corner.x * k * sqrt(l1) * v1 + corner.y * k * sqrt(l2) * v2;
  gl_Position = vec4(2.0 * px.x / viewport.x - 1.0, 1.0 - 2.0 * px.y / viewport.y, 0.0, 1.0);
  vColor = color;
  vPos = corner * k;
}`;
  const FS = `#version 300 es
precision highp float;
in vec4 vColor; in vec2 vPos; out vec4 frag;
void main() {
  float a = min(0.99, vColor.a * exp(-0.5 * dot(vPos, vPos)));
  if (a < 1.0 / 255.0) discard;
  frag = vec4(vColor.rgb * a, a);
}`;
  function shader(type, src) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, VS)); gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  gl.useProgram(prog);

  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  let loc = gl.getAttribLocation(prog, "corner"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const dataBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, dataBuf);
  [["center", 0], ["covA", 12], ["covB", 24]].forEach(([name, off]) => {
    const l = gl.getAttribLocation(prog, name); gl.enableVertexAttribArray(l);
    gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 36, off); gl.vertexAttribDivisor(l, 1);
  });
  const colorBuf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf);
  loc = gl.getAttribLocation(prog, "color"); gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 4, gl.UNSIGNED_BYTE, true, 0, 0); gl.vertexAttribDivisor(loc, 1);
  const uView = gl.getUniformLocation(prog, "view"), uFocal = gl.getUniformLocation(prog, "focal"),
        uViewport = gl.getUniformLocation(prog, "viewport");
  gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

  // Orbit camera around META.center, world Z up. The start distance makes the object fill about
  // 70 % of the height, like the turntable video next to it.
  const tanHalf = Math.tan(META.fov * Math.PI / 360), dist0 = META.radius / (0.7 * tanHalf);
  const cam = {};
  const reset = () => Object.assign(cam, { target: META.center.slice(), dist: dist0,
    az: META.azimuth * Math.PI / 180, el: META.elevation * Math.PI / 180 });
  reset();
  function viewMatrix() {
    const ce = Math.cos(cam.el), C = [0, 1, 2].map(i => cam.target[i] + cam.dist * [ce * Math.cos(cam.az), ce * Math.sin(cam.az), Math.sin(cam.el)][i]);
    const norm = v => { const l = Math.hypot(...v); return v.map(x => x / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const f = norm(cam.target.map((x, i) => x - C[i])), r = norm(cross(f, [0, 0, 1])), d = cross(f, r);
    const t = [r, d, f].map(row => -(row[0] * C[0] + row[1] * C[1] + row[2] * C[2]));
    return { m: new Float32Array([r[0], d[0], f[0], 0, r[1], d[1], f[1], 0, r[2], d[2], f[2], 0, t[0], t[1], t[2], 1]), r, d, f };
  }

  // Back-to-front order: counting sort on the camera depth (16-bit buckets).
  const sorted = new Float32Array(N * 9), sortedRgba = new Uint8Array(N * 4), depth = new Float32Array(N),
        keys = new Uint32Array(N), counts = new Uint32Array(65536), order = new Uint32Array(N);
  function sortSplats(v) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < N; i++) {
      const z = v.f[0] * DATA[9 * i] + v.f[1] * DATA[9 * i + 1] + v.f[2] * DATA[9 * i + 2];
      depth[i] = z; if (z < lo) lo = z; if (z > hi) hi = z;
    }
    const s = 65535 / Math.max(hi - lo, 1e-6);
    counts.fill(0);
    for (let i = 0; i < N; i++) { keys[i] = ((hi - depth[i]) * s) | 0; counts[keys[i]]++; }   // far first
    for (let i = 1; i < 65536; i++) counts[i] += counts[i - 1];
    for (let i = N - 1; i >= 0; i--) order[--counts[keys[i]]] = i;
    for (let j = 0; j < N; j++) {
      const i = order[j];
      sorted.set(DATA.subarray(9 * i, 9 * i + 9), 9 * j);
      sortedRgba.set(RGBA.subarray(4 * i, 4 * i + 4), 4 * j);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, dataBuf); gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, colorBuf); gl.bufferData(gl.ARRAY_BUFFER, sortedRgba, gl.DYNAMIC_DRAW);
  }

  // Reveal scales the slide (CSS transform or zoom), so the drawing buffer follows the on-screen
  // size, not the layout size. A hidden slide has size 0 and is drawn once it is shown.
  let queued = false;
  function draw() {
    queued = false;
    const rect = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const w = Math.round(rect.width * dpr), h = Math.round(rect.height * dpr);
    if (w === 0 || h === 0) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const v = viewMatrix();
    sortSplats(v);
    gl.viewport(0, 0, w, h);
    gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniformMatrix4fv(uView, false, v.m);
    gl.uniform1f(uFocal, 0.5 * h / tanHalf);
    gl.uniform2f(uViewport, w, h);
    gl.bindVertexArray(vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, N);
  }
  const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };

  let drag = null;
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => {
    e.preventDefault();   // no text selection, no focus change
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
    canvas.setPointerCapture(e.pointerId);
    box.classList.add("dragging");
  });
  const end = () => { drag = null; box.classList.remove("dragging"); };
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const v = viewMatrix(), s = cam.dist * 2 * tanHalf / canvas.getBoundingClientRect().height;
      for (let i = 0; i < 3; i++) cam.target[i] -= s * (dx * v.r[i] + dy * v.d[i]);
    } else {
      cam.az -= dx * 0.008;
      cam.el = Math.max(-1.5, Math.min(1.5, cam.el + dy * 0.008));
    }
    redraw();
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    cam.dist = Math.max(0.3 * dist0, Math.min(4 * dist0, cam.dist * Math.exp(e.deltaY * 0.002)));
    redraw();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { reset(); redraw(); });

  window.addEventListener("resize", redraw);
  if (window.Reveal) { Reveal.on("ready", redraw); Reveal.on("resize", redraw); Reveal.on("slidechanged", redraw); }
  redraw();
})();
