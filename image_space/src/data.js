/* Loading and parsing of the files under data/. */

// BASE_URL is './' (relative), so a built site works at any URL.
const DATA = `${import.meta.env.BASE_URL}data/`;

// The build id from the manifest goes on every other data URL, so files cached
// from an earlier version of a site are never mixed with new ones.
let build = '';
const dataUrl = (name) => DATA + name + build;

export async function loadManifest() {
  const response = await fetch(`${DATA}manifest.json`, { cache: 'no-cache' });
  if (!response.ok) throw new Error('Manifest load failed');
  const manifest = await response.json();
  build = manifest.build ? `?v=${manifest.build}` : '';
  return manifest;
}

const RANGE_COLUMNS = ['brightness', 'complexity', 'edge_density', 'outlier_score', 'cluster_confidence'];
const NOT_FILTERS = new Set(['id', 'filename', 'display_cluster', 'width', 'height', 'timestamp']);
const MAX_FILTER_VALUES = 200;

export const fetchJson = (name) =>
  fetch(dataUrl(name)).then(r => (r.ok ? r.json() : null)).catch(() => null);

const fetchOptional = (name, type) =>
  fetch(dataUrl(name)).then(r => (r.ok ? r[type]() : null)).catch(() => null);

/* data.bin: one 28-byte (v3) or 24-byte (v2) little-endian record per image. */
export async function loadPoints(manifest) {
  const response = await fetch(dataUrl('data.bin'));
  if (!response.ok) throw new Error('Binary load failed');
  const buffer = await response.arrayBuffer();
  const { count } = manifest;
  const stride = manifest.bytesPerImage || 24;
  const floats = new Float32Array(buffer), shorts = new Uint16Array(buffer);
  const column = (Type, source, step, offset) => Type.from({ length: count }, (_, i) => source[i * step + offset]);
  const float = (offset) => column(Float32Array, floats, stride / 4, offset);
  const short = (offset) => column(Uint16Array, shorts, stride / 2, offset);
  const points = {
    count,
    snapX: float(0), snapY: float(1), mapX: float(2), mapY: float(3),
    ai: short(8), u: short(9), v: short(10), cluster: short(11),
    year: new Int32Array(count),
  };
  if (stride === 28) Object.assign(points, { previewU: short(12), previewV: short(13) });
  return points;
}

/* Atlas files. Compressed files stay in a small cache, since the map and the
   detail panel often need the same one. */
export function atlasLevels(manifest, points) {
  const cache = new Map();
  const file = (url) => {
    let blob = cache.get(url);
    if (blob) {
      cache.delete(url); // re-insert as most recent
    } else {
      blob = fetch(url).then((r) => { if (!r.ok) throw new Error(url); return r.blob(); });
      blob.catch(() => cache.delete(url));
      if (cache.size >= 48) cache.delete(cache.keys().next().value);
    }
    cache.set(url, blob);
    return blob;
  };
  const makeLevel = (suffix, tile, u, v) => {
    // Older collections store previews on mostly empty sheets; decode only the used part.
    const width = new Uint32Array(manifest.atlasCount), height = new Uint32Array(manifest.atlasCount);
    for (let i = 0; i < points.count; i++) {
      const a = points.ai[i];
      if (u[i] + tile > width[a]) width[a] = u[i] + tile;
      if (v[i] + tile > height[a]) height[a] = v[i] + tile;
    }
    const url = (a) => dataUrl(`atlas_${a}${suffix}.${manifest.atlasFormat || 'jpg'}`);
    return {
      tile, u, v, ai: points.ai,
      load: async (a) => createImageBitmap(await file(url(a)), 0, 0, width[a], height[a]),
      thumb: async (id) => createImageBitmap(await file(url(points.ai[id])), u[id], v[id], tile, tile),
    };
  };
  const levels = [makeLevel('', manifest.thumbSize || 64, points.u, points.v)];
  if (points.previewU && manifest.hasPreviewAtlases) {
    levels.unshift(makeLevel('_preview', manifest.previewThumbSize || 64, points.previewU, points.previewV));
  }
  return levels;
}

/* The sheet holding every image at a small size. Collections made before
   overview.webp existed get one assembled here from their atlases. */
export async function loadOverview(manifest, points, levels, overview, onUpdate) {
  if (manifest.overview) {
    const response = await fetch(dataUrl('overview.webp'));
    if (!response.ok) throw new Error('Overview load failed');
    onUpdate(await createImageBitmap(await response.blob()), 1);
    return;
  }
  const { tile, columns } = overview;
  const [level] = levels;
  const canvas = document.createElement('canvas');
  canvas.width = columns * tile;
  canvas.height = Math.ceil(points.count / columns) * tile;
  const ctx = canvas.getContext('2d');
  const members = Array.from({ length: manifest.atlasCount }, () => []);
  for (let i = 0; i < points.count; i++) members[points.ai[i]].push(i);
  let next = 0, done = 0;
  const worker = async () => {
    while (next < members.length) {
      const atlas = next++;
      const bitmap = await level.load(atlas);
      for (const i of members[atlas]) {
        ctx.drawImage(
          bitmap, level.u[i], level.v[i], level.tile, level.tile,
          (i % columns) * tile, Math.floor(i / columns) * tile, tile, tile,
        );
      }
      bitmap.close();
      done++;
      if (done === members.length || done % 8 === 0) onUpdate(canvas, done / members.length);
    }
  };
  await Promise.all([worker(), worker(), worker(), worker()]);
}

/* Overview geometry, matching write_overview() in the pipeline. */
export function overviewShape(manifest, count) {
  if (manifest.overview) return manifest.overview;
  const columns = Math.ceil(Math.sqrt(count));
  const smallest = Math.min(manifest.thumbSize || 64, manifest.previewThumbSize || 64);
  const tile = [64, 32, 16, 8, 4].find(t => t <= smallest && t * columns <= 4096) ?? 4;
  return { tile, columns };
}

/* RFC 4180 rows. Files without quotes, and lines without them, take a fast path. */
function* csvRows(text) {
  let start = text.charCodeAt(0) === 0xfeff ? 1 : 0;
  while (start < text.length) {
    let end = text.indexOf('\n', start);
    if (end < 0) end = text.length;
    let line = text.slice(start, end);
    if (!line.includes('"')) {
      if (line.endsWith('\r')) line = line.slice(0, -1);
      if (line) yield line.split(',');
      start = end + 1;
      continue;
    }
    const fields = [];
    let i = start, open = true;
    while (open) {
      let value = '';
      if (text[i] === '"') {
        i++;
        for (;;) {
          const quote = text.indexOf('"', i);
          if (quote < 0) { value += text.slice(i); i = text.length; break; }
          value += text.slice(i, quote);
          i = quote + 1;
          if (text[i] !== '"') break;
          value += '"';
          i++;
        }
      }
      const from = i;
      while (i < text.length && text[i] !== ',' && text[i] !== '\n') i++;
      value += text.slice(from, i);
      fields.push(value.endsWith('\r') ? value.slice(0, -1) : value);
      open = text[i] === ',';
      i++;
    }
    yield fields;
    start = i;
  }
}

/* metadata.csv as columns: `text` holds every column, `numbers` the scores used by
   range sliders, and `categories` the columns offered as filters. */
export function parseMetadata(csv, count) {
  const rows = csvRows(csv);
  const columns = rows.next().value?.map(name => name.trim());
  if (!columns) return null;
  const text = Object.fromEntries(columns.map(name => [name, new Array(count).fill('')]));
  const lists = columns.map(name => text[name]);
  let r = 0;
  for (const row of rows) {
    if (r >= count) break;
    for (let c = 0; c < lists.length; c++) lists[c][r] = row[c]?.trim() ?? '';
    r++;
  }

  const numbers = {}, ranges = {}, categories = {};
  for (const name of columns) {
    if (RANGE_COLUMNS.includes(name)) {
      const values = Float32Array.from(text[name], value => parseFloat(value));
      let min = Infinity, max = -Infinity;
      for (const value of values) { if (value < min) min = value; if (value > max) max = value; }
      numbers[name] = values;
      if (max > min) ranges[name] = { min: Math.floor(min), max: Math.ceil(max) };
      continue;
    }
    if (NOT_FILTERS.has(name)) continue;
    const seen = new Map();
    for (const value of text[name]) {
      if (value && !seen.has(value)) seen.set(value, 0);
      if (seen.size > MAX_FILTER_VALUES) break;
    }
    if (!seen.size || seen.size > MAX_FILTER_VALUES) continue;
    if ([...seen.keys()].slice(0, 20).every(value => !isNaN(Number(value)))) continue;
    const values = [...seen.keys()].sort();
    values.forEach((value, i) => seen.set(value, i));
    categories[name] = { values, codes: Uint16Array.from(text[name], value => seen.get(value) ?? 65535) };
  }
  return { count, columns, text, numbers, ranges, categories };
}

export const loadMetadata = async (count) => {
  const csv = await fetchOptional('metadata.csv', 'text');
  return csv ? parseMetadata(csv, count) : null;
};

/* neighbors.bin: a (count, k) header, then k (uint32 id, float32 distance) pairs per image. */
export const loadNeighbors = async () => {
  const buffer = await fetchOptional('neighbors.bin', 'arrayBuffer');
  if (!buffer) return null;
  const [count, k] = new Uint32Array(buffer, 0, 2);
  const ids = new Uint32Array(buffer, 8, count * k * 2);
  return (id) => Array.from({ length: id < count ? k : 0 }, (_, j) => ids[(id * k + j) * 2]);
};

/* A CSV file of the images in `mask` (null = all), with every metadata column. */
export function exportCsv(meta, mask) {
  const quote = (value) => (/[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value);
  const lines = [meta.columns.map(quote).join(',')];
  for (let i = 0; i < meta.count; i++) {
    if (!mask || mask[i]) lines.push(meta.columns.map(name => quote(meta.text[name][i])).join(','));
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([lines.join('\r\n') + '\r\n'], { type: 'text/csv' }));
  link.download = 'imagespace-selection.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}
