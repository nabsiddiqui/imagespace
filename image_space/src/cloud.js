/* ImageCloud: WebGL2 renderer, camera, and pointer input for the image map.
 *
 * Every image is one instance in a single draw call. Positions and per-image
 * state live in two small textures, so moving 50,000 images between layouts is
 * animated entirely on the GPU, and nothing is drawn while nothing changes.
 *
 * Image detail comes in levels:
 *   0  overview.webp, one small sheet holding every image, always loaded
 *   1+ preview / full-size atlases, fetched only for images on screen that need
 *      them. Needed thumbnails are copied into fixed-size pools, so GPU memory
 *      does not grow with the collection.
 */

const ROW = 1024;               // images per row in the data textures
const ANIMATION_MS = 650;
const NOISE = 1, GREY = 2;      // state flags
const CLICK_SLOP = 5;           // px a pointer may move and still count as a click
const PICK_CELL = 128;

const VERTEX = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
layout(location=0) in uint aId;
uniform sampler2D uPos;
uniform usampler2D uState;
uniform vec2 uCenter, uView;
uniform float uZoom, uSize, uT, uColumns;
uniform vec3 uTiles;     // tile size per level
uniform vec2 uPerRow;    // tiles per row in each pool
uniform vec3 uMark;      // highlight pass: scale, minimum px, ring px (scale 0 = normal pass)
out vec2 vAt;
flat out vec3 vTile;     // tile origin x, y and size
flat out float vRatio;   // texels per device pixel
flat out float vAlpha;
flat out int vLevel;
flat out int vFlags;
void main() {
  ivec2 at = ivec2(int(aId) & ${ROW - 1}, int(aId) / ${ROW});
  vec4 p = texelFetch(uPos, at, 0);
  uvec4 s = texelFetch(uState, at, 0);
  bool mark = uMark.x > 0.0;
  if (s.r == 0u && !mark) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  float px = mark ? max(uSize * uZoom * uMark.x, uMark.y) : max(uSize * uZoom, 1.0);
  float margin = mark ? uMark.z : 0.5; // half a pixel of room for smooth edges
  vec2 corner = (vec2(gl_VertexID & 1, gl_VertexID >> 1) - 0.5) * (px + margin * 2.0);
  vec2 screen = (mix(p.xy, p.zw, uT) - uCenter) * uZoom + corner;
  gl_Position = vec4(screen / (uView * 0.5) * vec2(1.0, -1.0), 0.0, 1.0);
  vAt = corner / px + 0.5;
  vFlags = int(s.g) & 3;
  vLevel = int(s.g) >> 2;
  int slot = vLevel == 0 ? int(aId) : int(s.b) | (int(s.a) << 8);
  int columns = int(vLevel == 0 ? uColumns : uPerRow[vLevel - 1]);
  float tile = uTiles[vLevel];
  vTile = vec3(vec2(slot % columns, slot / columns) * tile, tile);
  vRatio = tile / px;
  vAlpha = mark ? 1.0 : float(s.r) / 255.0;
}`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uOverview, uPool1, uPool2;
uniform vec3 uRing;
uniform bool uReady;
uniform vec3 uMark;
in vec2 vAt;
flat in vec3 vTile;
flat in float vRatio;
flat in float vAlpha;
flat in int vLevel;
flat in int vFlags;
out vec4 color;
vec3 tap(vec2 at) {
  vec2 p = vTile.xy + clamp(at * vTile.z, 0.5, vTile.z - 0.5);
  return vLevel == 1
    ? textureLod(uPool1, p / vec2(textureSize(uPool1, 0)), 0.0).rgb
    : textureLod(uPool2, p / vec2(textureSize(uPool2, 0)), 0.0).rgb;
}
void main() {
  float alpha = vAlpha;
  if (uMark.x > 0.0) {
    if (any(lessThan(vAt, vec2(0.0))) || any(greaterThan(vAt, vec2(1.0)))) {
      color = vec4(uRing, 1.0);
      return;
    }
  } else {
    // Edge pixels are drawn by how much of them the image covers. Without this,
    // grids of tiny images show a plaid pattern of uneven gaps.
    vec2 inside = (0.5 - abs(vAt - 0.5)) * vTile.z / vRatio;
    vec2 cover = clamp(inside + 0.5, 0.0, 1.0);
    alpha *= cover.x * cover.y;
  }
  vec3 c = vec3(0.86, 0.84, 0.82);
  if (vLevel > 0) {
    // Four taps per pixel keep minified thumbnails from shimmering.
    vec2 d = vec2(0.25, -0.25) * vRatio / vTile.z;
    c = (tap(vAt + d.xx) + tap(vAt + d.xy) + tap(vAt + d.yx) + tap(vAt + d.yy)) * 0.25;
  } else if (uReady) {
    // Mip levels line up with tiles, so clamping keeps neighbours from bleeding in.
    float lod = clamp(log2(vRatio), 0.0, log2(vTile.z) - 1.0);
    float edge = 0.5 * exp2(ceil(lod));
    vec2 p = vTile.xy + clamp(vAt * vTile.z, edge, vTile.z - edge);
    c = textureLod(uOverview, p / vec2(textureSize(uOverview, 0)), lod).rgb;
  }
  // Unclustered images: luminance mapped onto a dark-indigo to light-iris ramp.
  // A single hue stays distinct even from black-and-white originals.
  if ((vFlags & ${NOISE}) != 0) {
    c = mix(vec3(0.165, 0.153, 0.247), vec3(0.769, 0.655, 0.906), dot(c, vec3(0.299, 0.587, 0.114)));
  }
  if ((vFlags & ${GREY}) != 0) c *= 0.8;
  color = vec4(c * alpha, alpha);
}`;

const easeOut = (t) => 1 - Math.pow(1 - t, 4);

/* Fixed-size texture of equal tiles with clock eviction. */
class TilePool {
  constructor(gl, tile, side, count) {
    this.tile = tile;
    this.perRow = Math.floor(side / tile);
    this.slotOf = new Int32Array(count).fill(-1);
    this.owner = new Int32Array(this.perRow * this.perRow).fill(-1);
    this.stamp = new Uint32Array(this.owner.length);
    this.hand = 0;
    this.texture = makeTexture(gl, gl.RGBA8, side, side, gl.LINEAR);
    this.frame = makeFrame(gl, this.texture);
  }
  touch(id, tick) { this.stamp[this.slotOf[id]] = tick; }
  /* A slot for `id`, evicting a tile not needed in this tick; -1 when full. */
  acquire(id, tick) {
    for (let tries = 0; tries < this.owner.length; tries++) {
      const slot = this.hand;
      this.hand = (this.hand + 1) % this.owner.length;
      if (this.owner[slot] >= 0 && this.stamp[slot] === tick) continue;
      if (this.owner[slot] >= 0) this.slotOf[this.owner[slot]] = -1;
      this.owner[slot] = id;
      this.stamp[slot] = tick;
      this.slotOf[id] = slot;
      return slot;
    }
    return -1;
  }
}

function makeTexture(gl, format, width, height, filter, levels = 1) {
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, levels, format, width, height);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, levels > 1 ? gl.LINEAR_MIPMAP_LINEAR : filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return texture;
}

function makeFrame(gl, texture, level = 0) {
  const frame = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, level);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return frame;
}

function makeProgram(gl) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const logs = gl.getAttachedShaders(program).map(s => gl.getShaderInfoLog(s)).join('\n');
    throw new Error(`Shader failed to build: ${gl.getProgramInfoLog(program)} ${logs}`);
  }
  return program;
}

export class ImageCloud {
  /* `levels`: atlas levels from coarse to fine, each { tile, ai, u, v, load(atlas) }
     where load() resolves to an ImageBitmap whose origin matches u and v. */
  constructor(canvas, { count, size, overview, levels, noise, maxZoom, small }) {
    const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, powerPreference: 'high-performance' });
    if (!gl) throw new Error('This browser does not support WebGL 2, which the viewer needs.');
    this.canvas = canvas;
    this.gl = gl;
    this.count = count;
    this.size = size;
    this.overview = overview;
    this.levels = levels.slice(0, 2);
    this.noise = noise;
    this.maxZoom = maxZoom;
    this.minZoom = 0;
    this.small = small;

    this.camera = { x: 0, y: 0, zoom: 0.01 };
    this.targets = new Float32Array(count * 2);
    this.alpha = new Uint8Array(count).fill(255);
    this.grey = new Uint8Array(count);
    this.tint = true;
    this.rank = new Uint32Array(count);
    this.hovered = -1;
    this.selected = -1;
    this.dwelled = -1;          // hovered long enough to deserve a sharper version
    this.onHover = this.onClick = () => {};
    this.viewListeners = new Set();
    this.insets = { left: 0, bottom: 0 }; // px covered by panels, avoided by fit()

    const height = Math.ceil(count / ROW);
    this.positions = new Float32Array(ROW * height * 4);
    this.state = new Uint8Array(ROW * height * 4);
    this.program = makeProgram(gl);
    this.uniforms = {};
    for (let i = 0; i < gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS); i++) {
      const { name } = gl.getActiveUniform(this.program, i);
      this.uniforms[name] = gl.getUniformLocation(this.program, name);
    }
    this.positionTexture = makeTexture(gl, gl.RGBA32F, ROW, height, gl.NEAREST);
    this.stateTexture = makeTexture(gl, gl.RGBA8UI, ROW, height, gl.NEAREST);
    this.overviewTexture = makeTexture(
      gl, gl.RGBA8, overview.columns * overview.tile, Math.ceil(count / overview.columns) * overview.tile,
      gl.LINEAR, Math.log2(overview.tile) + 1,
    );
    this.ready = false;
    this.pools = [];            // created on first use
    this.atlases = new Map();   // "level:atlas" -> { texture, frame, tick }
    this.inflight = new Map();
    this.retryAt = new Map();
    this.tick = 0;
    this.wanted = 0;

    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    this.orderBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, Uint32Array.from({ length: count }, (_, i) => i), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(0, 1);
    this.markVao = gl.createVertexArray();

    this.abort = new AbortController();
    this.#listen();
    this.resize();
  }

  destroy() {
    this.destroyed = true;
    this.abort.abort();
    this.observer?.disconnect();
    cancelAnimationFrame(this.frameRequest);
    clearTimeout(this.streamTimer);
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }

  /* ── Data ─────────────────────────────────────── */

  /* Draw the overview sheet; `source` covers the full sheet. */
  setOverview(source, ready = true) {
    const { gl } = this;
    gl.bindTexture(gl.TEXTURE_2D, this.overviewTexture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.generateMipmap(gl.TEXTURE_2D);
    this.ready = true;
    this.invalidate();
    if (ready) this.#scheduleStream();
  }

  /* The overview shrunk to `side` x `side` RGBA pixels per image, from its mip levels. */
  colorSamples(side) {
    const { gl, overview: { columns, tile }, count } = this;
    const width = columns * side, height = Math.ceil(count / columns) * side;
    const frame = makeFrame(gl, this.overviewTexture, Math.log2(tile / side));
    const pixels = new Uint8Array(width * height * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(frame);
    return pixels;
  }

  /* Move to a new layout. `order` lists ids from back to front. */
  setLayout({ targets, order }, animate = true) {
    const { gl, count, positions } = this;
    const t = this.#progress();
    this.#setHovered(-1);
    for (let i = 0; i < count; i++) {
      const o = i * 4;
      const x = targets[i * 2], y = targets[i * 2 + 1];
      positions[o] = animate ? positions[o] + (positions[o + 2] - positions[o]) * t : x;
      positions[o + 1] = animate ? positions[o + 1] + (positions[o + 3] - positions[o + 1]) * t : y;
      positions[o + 2] = x;
      positions[o + 3] = y;
    }
    this.targets = targets;
    this.moveStart = animate ? performance.now() : -Infinity;
    gl.bindTexture(gl.TEXTURE_2D, this.positionTexture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ROW, positions.length / ROW / 4, gl.RGBA, gl.FLOAT, positions);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.orderBuffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, order);
    for (let i = 0; i < count; i++) this.rank[order[i]] = i;
    this.#buildPickGrid();
    this.invalidate();
    this.#scheduleStream();
  }

  /* Per-image visibility: alpha 0-255 and a greyed-out flag. `tint` colors the
     unclustered images indigo. */
  setAppearance(alpha, grey, tint) {
    this.alpha = alpha;
    this.grey = grey;
    this.tint = tint;
    this.stateDirty = true;
    this.invalidate();
    this.#scheduleStream();
  }

  setSelected(id) {
    this.selected = id;
    this.stateDirty = true;
    this.invalidate();
    this.#scheduleStream();
  }

  /* ── Camera ───────────────────────────────────── */

  get width() { return this.canvas.clientWidth; }
  get height() { return this.canvas.clientHeight; }

  toWorld(x, y) {
    const { camera } = this;
    return { x: camera.x + (x - this.width / 2) / camera.zoom, y: camera.y + (y - this.height / 2) / camera.zoom };
  }

  resize() {
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(this.width * this.dpr)), h = Math.max(1, Math.round(this.height * this.dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.#moved();
  }

  #clampZoom(zoom) { return Math.min(this.maxZoom, Math.max(this.minZoom, zoom)); }

  moveTo({ x = this.camera.x, y = this.camera.y, zoom = this.camera.zoom }, ms = 0) {
    zoom = this.#clampZoom(zoom);
    this.glide = null;
    if (ms > 0) {
      this.#setHovered(-1);
      this.flight = { from: { ...this.camera }, to: { x, y, zoom }, start: performance.now(), ms };
    } else {
      this.flight = null;
      this.camera = { x, y, zoom };
    }
    this.#moved();
  }

  /* Bounds of every image not hidden, or null. */
  bounds() {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < this.count; i++) {
      if (!this.alpha[i]) continue;
      const x = this.targets[i * 2], y = this.targets[i * 2 + 1];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    return minX <= maxX ? { minX, minY, maxX, maxY } : null;
  }

  fit(ms = 0) {
    const b = this.bounds();
    if (!b) return;
    const pad = this.size * 2;
    // Center the images in the part of the screen the panels leave free.
    const { left, bottom } = this.insets;
    const width = Math.max(100, this.width - left), height = Math.max(100, this.height - bottom);
    const fitted = Math.min(this.maxZoom, width / (b.maxX - b.minX + pad), height / (b.maxY - b.minY + pad));
    this.minZoom = fitted / 4;
    this.home = {
      x: (b.minX + b.maxX - left / fitted) / 2,
      y: (b.minY + b.maxY + bottom / fitted) / 2,
      zoom: fitted,
    };
    this.moveTo(this.home, ms);
  }

  /* Where the camera is heading, or null when it shows the whole layout. */
  get place() {
    const { x, y, zoom } = this.flight?.to ?? this.camera;
    const { home } = this;
    const near = home && Math.abs(zoom / home.zoom - 1) < 0.01 && Math.hypot(x - home.x, y - home.y) * zoom < 2;
    return near ? null : { x, y, zoom };
  }

  zoomBy(factor, ms = 200) {
    const base = this.flight?.to.zoom ?? this.camera.zoom;
    this.moveTo({ ...this.camera, zoom: base * factor }, ms);
  }

  #zoomAt(x, y, factor) {
    const before = this.toWorld(x, y);
    const zoom = this.#clampZoom(this.camera.zoom * factor);
    this.moveTo({ x: before.x - (x - this.width / 2) / zoom, y: before.y - (y - this.height / 2) / zoom, zoom });
  }

  #moved() {
    this.invalidate();
    for (const listener of this.viewListeners) listener();
    this.#scheduleStream();
  }

  /* ── Input ────────────────────────────────────── */

  #listen() {
    const { canvas } = this;
    const on = (type, fn, options) => canvas.addEventListener(type, fn, { signal: this.abort.signal, ...options });
    const pointers = new Map();
    let down = null, pinch = null, velocity = null;
    canvas.style.touchAction = 'none';

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);

    on('webglcontextlost', (e) => e.preventDefault());
    on('webglcontextrestored', () => window.location.reload());

    on('pointerdown', (e) => {
      if (e.button > 0) return;
      canvas.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
      down = pointers.size === 1 ? { x: e.offsetX, y: e.offsetY } : null;
      velocity = { x: 0, y: 0, t: e.timeStamp };
      this.flight = this.glide = null;
      pinch = null;
    });

    on('pointermove', (e) => {
      const last = pointers.get(e.pointerId);
      if (!last) {
        if (e.pointerType !== 'touch') this.#hover(e.offsetX, e.offsetY);
        return;
      }
      const dx = e.offsetX - last.x, dy = e.offsetY - last.y;
      pointers.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
      if (down && Math.hypot(e.offsetX - down.x, e.offsetY - down.y) > CLICK_SLOP) down = null;
      if (pointers.size === 1) {
        if (down) return;
        this.#setHovered(-1);
        const { zoom } = this.camera;
        const dt = Math.max(1, e.timeStamp - velocity.t);
        const blend = Math.min(1, dt / 40);
        velocity = {
          x: velocity.x + (dx / dt - velocity.x) * blend,
          y: velocity.y + (dy / dt - velocity.y) * blend,
          t: e.timeStamp,
        };
        this.camera = { x: this.camera.x - dx / zoom, y: this.camera.y - dy / zoom, zoom };
        this.#moved();
      } else if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const next = { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, spread: Math.hypot(a.x - b.x, a.y - b.y) || 1 };
        if (pinch) {
          const { zoom } = this.camera;
          this.camera = { x: this.camera.x - (next.x - pinch.x) / zoom, y: this.camera.y - (next.y - pinch.y) / zoom, zoom };
          this.#zoomAt(next.x, next.y, next.spread / pinch.spread);
        }
        pinch = next;
      }
    });

    const release = (e) => {
      if (!pointers.delete(e.pointerId)) return;
      pinch = null;
      if (down && e.type === 'pointerup') {
        const id = this.pick(e.offsetX, e.offsetY);
        if (id >= 0) this.onClick(id);
      } else if (!pointers.size && velocity && e.timeStamp - velocity.t < 60 && Math.hypot(velocity.x, velocity.y) > 0.05) {
        this.glide = { ...velocity, t: performance.now() };
        this.invalidate();
      }
      down = null;
    };
    on('pointerup', release);
    on('pointercancel', release);
    on('pointerleave', () => { if (!pointers.size) this.#setHovered(-1); });

    on('wheel', (e) => {
      e.preventDefault();
      if (this.sidewaysPan && !e.ctrlKey && !e.metaKey && Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        this.moveTo({ x: this.camera.x + e.deltaX * 2 / this.camera.zoom });
        return;
      }
      const lines = e.deltaMode ? 20 : 1;
      const speed = e.ctrlKey ? 0.01 : 0.0022; // pinch gestures arrive as small ctrl+wheel steps
      this.#zoomAt(e.offsetX, e.offsetY, Math.pow(2, -e.deltaY * lines * speed));
      this.#hover(e.offsetX, e.offsetY);
    }, { passive: false });
  }

  #hover(x, y) {
    if (this.hoverPoint) { this.hoverPoint = { x, y }; return; }
    // At most one lookup per frame, however fast the mouse reports.
    this.hoverPoint = { x, y };
    requestAnimationFrame(() => {
      const point = this.hoverPoint;
      this.hoverPoint = null;
      if (!this.destroyed) this.#setHovered(this.pick(point.x, point.y), point);
    });
  }

  #setHovered(id, point) {
    if (id === this.hovered) return;
    this.hovered = id;
    this.canvas.style.cursor = id >= 0 ? 'pointer' : 'default';
    this.onHover(id, point);
    this.invalidate();
    // Fetch a sharper version only if the pointer rests on the image.
    clearTimeout(this.dwellTimer);
    this.dwelled = -1;
    this.dwellTimer = setTimeout(() => { this.dwelled = id; this.stateDirty = true; this.#scheduleStream(); }, 120);
  }

  #buildPickGrid() {
    const { targets, count } = this;
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < count * 2; i += 2) {
      minX = Math.min(minX, targets[i]); maxX = Math.max(maxX, targets[i]);
      minY = Math.min(minY, targets[i + 1]); maxY = Math.max(maxY, targets[i + 1]);
    }
    const cell = Math.max(PICK_CELL, this.size, Math.max(maxX - minX, maxY - minY) / 2000);
    const columns = Math.floor((maxX - minX) / cell) + 1, rows = Math.floor((maxY - minY) / cell) + 1;
    const start = new Uint32Array(columns * rows + 1);
    const cellOf = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
      cellOf[i] = Math.floor((targets[i * 2 + 1] - minY) / cell) * columns + Math.floor((targets[i * 2] - minX) / cell);
      start[cellOf[i] + 1]++;
    }
    for (let c = 1; c < start.length; c++) start[c] += start[c - 1];
    const fill = start.slice(), ids = new Uint32Array(count);
    for (let i = 0; i < count; i++) ids[fill[cellOf[i]]++] = i;
    this.grid = { minX, minY, cell, columns, rows, start, ids };
  }

  /* The image drawn on top at a screen point, else the closest one nearby, else -1. */
  pick(x, y) {
    if (!this.grid) return -1;
    const { grid, targets, alpha, rank, camera } = this;
    const world = this.toWorld(x, y);
    const half = this.size / 2, reach = Math.max(half, 10 / camera.zoom);
    const c0 = Math.max(0, Math.floor((world.x - reach - grid.minX) / grid.cell));
    const c1 = Math.min(grid.columns - 1, Math.floor((world.x + reach - grid.minX) / grid.cell));
    const r0 = Math.max(0, Math.floor((world.y - reach - grid.minY) / grid.cell));
    const r1 = Math.min(grid.rows - 1, Math.floor((world.y + reach - grid.minY) / grid.cell));
    let top = -1, near = -1, nearest = reach * reach;
    for (let r = r0; r <= r1; r++) {
      for (let k = grid.start[r * grid.columns + c0]; k < grid.start[r * grid.columns + c1 + 1]; k++) {
        const id = grid.ids[k];
        if (!alpha[id] || this.grey[id]) continue; // filtered-out images do not react
        const dx = targets[id * 2] - world.x, dy = targets[id * 2 + 1] - world.y;
        if (Math.abs(dx) <= half && Math.abs(dy) <= half) {
          if (top < 0 || rank[id] > rank[top]) top = id;
        } else if (dx * dx + dy * dy < nearest) {
          nearest = dx * dx + dy * dy;
          near = id;
        }
      }
    }
    return top >= 0 ? top : near;
  }

  /* ── Streaming detail ─────────────────────────── */

  #scheduleStream() {
    if (this.streamTimer || !this.ready || !this.levels.length || this.destroyed) return;
    this.streamTimer = setTimeout(() => { this.streamTimer = 0; this.#stream(); }, 80);
  }

  /* Finest level worth showing for an image drawn at `px` device pixels (0 = overview). */
  #levelFor(px) {
    if (px <= this.overview.tile * 1.5) return 0;
    const i = this.levels.findIndex(level => level.tile * 1.15 >= px);
    return i < 0 ? this.levels.length : i + 1;
  }

  #stream() {
    const { camera, targets, alpha, count, size, dpr } = this;
    const tick = ++this.tick;
    const wanted = this.#levelFor(size * camera.zoom * dpr);
    let changed = this.stateDirty || wanted !== this.wanted;
    this.wanted = wanted;

    const focus = [this.selected, this.dwelled].filter(id => id >= 0);
    let ids = [];
    if (wanted > 0) {
      const halfW = this.width / 2 / camera.zoom + size, halfH = this.height / 2 / camera.zoom + size;
      for (let i = 0; i < count; i++) {
        if (alpha[i] < 128) continue; // hidden and dimmed images do not need detail
        if (Math.abs(targets[i * 2] - camera.x) < halfW && Math.abs(targets[i * 2 + 1] - camera.y) < halfH) ids.push(i);
      }
      const side = this.small ? 2048 : 4096;
      const capacity = Math.floor(side / this.levels[wanted - 1].tile) ** 2 - focus.length;
      if (ids.length > capacity) { // keep the ones nearest the center
        const distance = (i) => (targets[i * 2] - camera.x) ** 2 + (targets[i * 2 + 1] - camera.y) ** 2;
        ids = ids.map(i => [distance(i), i]).sort((a, b) => a[0] - b[0]).slice(0, capacity).map(e => e[1]);
      }
    }

    const needed = new Map(); // "level:atlas" -> number of images waiting for it
    const collect = (list, target) => {
      for (let l = 1; l <= target; l++) {
        const level = this.levels[l - 1];
        const pool = this.pools[l - 1] ??= new TilePool(this.gl, level.tile, this.small ? 2048 : 4096, count);
        for (const id of list) {
          if (pool.slotOf[id] >= 0) { pool.touch(id, tick); continue; }
          if (l < target && this.pools[target - 1]?.slotOf[id] >= 0) continue; // already sharper
          const key = `${l}:${level.ai[id]}`;
          const atlas = this.atlases.get(key);
          if (!atlas) { needed.set(key, (needed.get(key) || 0) + 1); continue; }
          atlas.tick = tick;
          const slot = pool.acquire(id, tick);
          if (slot < 0) break;
          this.#copyTile(atlas, level, pool, id, slot);
          changed = true;
        }
      }
    };
    collect(ids, wanted);
    if (focus.length) collect(focus, Math.max(wanted, 1));
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);

    this.#trimAtlases(tick);
    this.#request(needed);
    if (changed) { this.stateDirty = true; this.invalidate(); }
  }

  #copyTile(atlas, level, pool, id, slot) {
    const { gl } = this;
    const t = level.tile, u = level.u[id], v = level.v[id];
    const x = (slot % pool.perRow) * t, y = Math.floor(slot / pool.perRow) * t;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, atlas.frame);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, pool.frame);
    gl.blitFramebuffer(u, v, u + t, v + t, x, y, x + t, y + t, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  }

  /* Decoded atlases are only a staging area: keep about 128 MB of recent ones. */
  #trimAtlases(tick) {
    let bytes = 0;
    for (const atlas of this.atlases.values()) bytes += atlas.bytes;
    const limit = this.small ? 32e6 : 128e6;
    if (bytes <= limit) return;
    for (const [key, atlas] of [...this.atlases].sort((a, b) => a[1].tick - b[1].tick)) {
      if (bytes <= limit || atlas.tick === tick) break;
      this.gl.deleteFramebuffer(atlas.frame);
      this.gl.deleteTexture(atlas.texture);
      this.atlases.delete(key);
      bytes -= atlas.bytes;
    }
  }

  #request(needed) {
    const now = performance.now();
    const parallel = this.small ? 2 : 6;
    // Coarser levels first, then the atlases that cover the most images.
    const queue = [...needed].sort((a, b) => a[0][0] - b[0][0] || b[1] - a[1]);
    for (const [key] of queue) {
      if (this.inflight.size >= parallel) break;
      if (this.inflight.has(key) || this.retryAt.get(key) > now) continue;
      const [level, index] = key.split(':').map(Number);
      const job = this.levels[level - 1].load(index)
        .then((bitmap) => { if (!this.destroyed) this.#addAtlas(key, bitmap); bitmap.close(); })
        .catch(() => { this.retryAt.set(key, performance.now() + 5000); setTimeout(() => this.#scheduleStream(), 5100); })
        .finally(() => { this.inflight.delete(key); this.#scheduleStream(); });
      this.inflight.set(key, job);
    }
  }

  #addAtlas(key, bitmap) {
    const { gl } = this;
    const texture = makeTexture(gl, gl.RGBA8, bitmap.width, bitmap.height, gl.NEAREST);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, bitmap);
    this.atlases.set(key, {
      texture, frame: makeFrame(gl, texture), tick: this.tick, bytes: bitmap.width * bitmap.height * 4,
    });
  }

  /* ── Drawing ──────────────────────────────────── */

  invalidate() {
    if (this.frameRequest || this.destroyed) return;
    this.frameRequest = requestAnimationFrame((now) => { this.frameRequest = 0; this.#frame(now); });
  }

  #progress(now = performance.now()) {
    return easeOut(Math.min(1, Math.max(0, (now - (this.moveStart ?? -Infinity)) / ANIMATION_MS)));
  }

  #frame(now) {
    const { flight, glide } = this;
    if (flight) {
      const t = Math.min(1, Math.max(0, (now - flight.start) / flight.ms));
      const e = easeOut(t);
      const { from, to } = flight;
      // Interpolate zoom geometrically and the center in step with it, so long
      // zooms move at an even pace instead of rushing at one end.
      const zoom = from.zoom * Math.pow(to.zoom / from.zoom, e);
      const ratio = Math.abs(to.zoom / from.zoom - 1) < 1e-3 ? e : (1 / from.zoom - 1 / zoom) / (1 / from.zoom - 1 / to.zoom);
      this.camera = t === 1 ? { ...to } : { x: from.x + (to.x - from.x) * ratio, y: from.y + (to.y - from.y) * ratio, zoom };
      if (t === 1) this.flight = null;
      this.#moved();
    } else if (glide) {
      const dt = Math.min(50, Math.max(0, now - glide.t));
      const decay = Math.exp(-dt / 300);
      this.camera.x -= glide.x * dt / this.camera.zoom;
      this.camera.y -= glide.y * dt / this.camera.zoom;
      this.glide = Math.hypot(glide.x, glide.y) > 0.02 ? { x: glide.x * decay, y: glide.y * decay, t: now } : null;
      this.#moved();
    }
    if (this.stateDirty) this.#uploadState();
    this.#draw(now);
    if (this.#progress(now) < 1) this.invalidate();
  }

  #uploadState() {
    const { gl, state, alpha, grey, noise, tint, count, wanted } = this;
    const [pool1, pool2] = this.pools;
    const slots1 = pool1?.slotOf, slots2 = pool2?.slotOf;
    const put = (i, level, slot) => {
      const o = i * 4;
      state[o] = alpha[i];
      state[o + 1] = (tint && noise[i] ? NOISE : 0) | (grey[i] ? GREY : 0) | (level << 2);
      state[o + 2] = slot & 255;
      state[o + 3] = slot >> 8;
    };
    for (let i = 0; i < count; i++) {
      if (wanted > 1 && slots2 && slots2[i] >= 0) put(i, 2, slots2[i]);
      else if (wanted > 0 && slots1 && slots1[i] >= 0) put(i, 1, slots1[i]);
      else if (wanted > 0 && slots2 && slots2[i] >= 0) put(i, 2, slots2[i]);
      else put(i, 0, 0);
    }
    for (const i of [this.selected, this.dwelled]) {
      if (i >= 0 && slots2?.[i] >= 0) put(i, 2, slots2[i]);
      else if (i >= 0 && slots1?.[i] >= 0) put(i, 1, slots1[i]);
    }
    gl.bindTexture(gl.TEXTURE_2D, this.stateTexture);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ROW, state.length / ROW / 4, gl.RGBA_INTEGER, gl.UNSIGNED_BYTE, state);
    this.stateDirty = false;
  }

  #draw(now) {
    const { gl, uniforms: u, camera, dpr, canvas, levels, pools } = this;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.980, 0.957, 0.929, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.program);
    const textures = [
      [u.uPos, this.positionTexture], [u.uState, this.stateTexture], [u.uOverview, this.overviewTexture],
      [u.uPool1, pools[0]?.texture ?? this.overviewTexture], [u.uPool2, pools[1]?.texture ?? this.overviewTexture],
    ];
    textures.forEach(([location, texture], unit) => {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(location, unit);
    });
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform2f(u.uCenter, camera.x, camera.y);
    gl.uniform2f(u.uView, canvas.width, canvas.height);
    gl.uniform1f(u.uZoom, camera.zoom * dpr);
    gl.uniform1f(u.uSize, this.size);
    gl.uniform1f(u.uT, this.#progress(now));
    gl.uniform1f(u.uColumns, this.overview.columns);
    gl.uniform3f(u.uTiles, this.overview.tile, levels[0]?.tile ?? 1, levels[1]?.tile ?? 1);
    gl.uniform2f(u.uPerRow, pools[0]?.perRow ?? 1, pools[1]?.perRow ?? 1);
    gl.uniform1i(u.uReady, this.ready ? 1 : 0);
    gl.uniform3f(u.uMark, 0, 0, 0);
    gl.bindVertexArray(this.vao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, this.count);

    // Selected and hovered images are drawn again on top, enlarged and ringed.
    gl.bindVertexArray(this.markVao);
    const mark = (id, scale, minPx, ring, r, g, b) => {
      if (id < 0 || !this.alpha[id]) return;
      gl.vertexAttribI4ui(0, id, 0, 0, 0);
      gl.uniform3f(u.uMark, scale, minPx * dpr, ring * dpr);
      gl.uniform3f(u.uRing, r, g, b);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    };
    mark(this.selected, 1.1, 28, 3, 0.157, 0.412, 0.514);
    if (this.hovered !== this.selected) mark(this.hovered, 1.25, 36, 2, 0.918, 0.616, 0.204);
    gl.bindVertexArray(null);
  }
}
