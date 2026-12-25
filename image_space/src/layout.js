/* Layouts, filters, and clusters, computed over typed arrays indexed by image id. */

export const NOISE_CLUSTER = 65535;
export const NOISE_COLOR = '#9893a5';
const CLUSTER_COLORS = [
  '#286983', '#56949f', '#ea9d34', '#b4637a', '#907aa9',
  '#d7827e', '#569f84', '#9893a5', '#c4a7e7', '#797593',
];

// Images are compared by color at this many pixels per side.
export const COLOR_SAMPLES = 4;
// An image reads as gray when even its most colorful quarter is below this OKLab chroma.
const MIN_CHROMA = 0.025;
const HUE_BINS = 24;

/* In these views images keep their place, so filters dim instead of rearranging. */
export const isMapView = (view) => view === 'tsne' || view === 'snap';

/* Clusters, largest first, with the unclustered group last. */
export function findClusters({ count, cluster, mapX, mapY }) {
  const groups = new Map();
  for (let i = 0; i < count; i++) {
    let g = groups.get(cluster[i]);
    if (!g) groups.set(cluster[i], g = { id: cluster[i], count: 0, x: 0, y: 0, reach: 0, nearest: -1 });
    g.count++;
    g.x += mapX[i];
    g.y += mapY[i];
  }
  for (const g of groups.values()) {
    g.x /= g.count;
    g.y /= g.count;
    g.isNoise = g.id === NOISE_CLUSTER;
    g.color = g.isNoise ? NOISE_COLOR : CLUSTER_COLORS[g.id % CLUSTER_COLORS.length];
    g.closest = Infinity;
  }
  for (let i = 0; i < count; i++) {
    const g = groups.get(cluster[i]);
    const d = Math.hypot(mapX[i] - g.x, mapY[i] - g.y);
    if (d > g.reach) g.reach = d;
    if (d < g.closest) { g.closest = d; g.nearest = i; }
  }
  return [...groups.values()].sort((a, b) => a.isNoise - b.isNoise || b.count - a.count);
}

/* Back-to-front order for the similarity map: unclustered images first, then
   clustered ones, with those nearest their cluster's center on top. */
export function mapOrder({ count, cluster, mapX, mapY }, clusters) {
  const byId = new Map(clusters.map(c => [c.id, c]));
  const SLOTS = 2 ** 24;
  const keys = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const c = byId.get(cluster[i]);
    const depth = c.isNoise ? 0
      : 1 + Math.round((1 - Math.hypot(mapX[i] - c.x, mapY[i] - c.y) / (c.reach || 1)) * 1000);
    keys[i] = depth * SLOTS + i;
  }
  keys.sort();
  return Uint32Array.from(keys, key => key % SLOTS);
}

/* The nearly square grid that `n` images fill with the fewest empty places. */
function fullestGrid(n) {
  const root = Math.sqrt(n);
  let best = null;
  for (let columns = Math.max(1, Math.floor(root * 0.92)); columns <= Math.ceil(root * 1.08); columns++) {
    const rows = Math.ceil(n / columns), empty = columns * rows - n;
    if (!best || empty < best.empty) best = { columns, rows, empty };
  }
  return best ?? { columns: 1, rows: 0 };
}

/* Arrange images for a view. `mask` marks the images that pass the filters (null
   = all). In grid-like views the rest stay where they were, because they are hidden. */
export function arrange(view, points, mask, size, previous) {
  const { count, snapX, snapY, mapX, mapY } = points;
  const targets = new Float32Array(count * 2);
  if (isMapView(view)) {
    const [xs, ys] = view === 'snap' ? [snapX, snapY] : [mapX, mapY];
    for (let i = 0; i < count; i++) {
      targets[i * 2] = xs[i];
      targets[i * 2 + 1] = ys[i];
    }
    return targets;
  }

  if (previous) targets.set(previous);
  let ids = [];
  for (let i = 0; i < count; i++) if (!mask || mask[i]) ids.push(i);
  const n = ids.length;
  const step = size * 1.4;
  const place = (list, columns, firstRow, rows) => {
    const left = -(columns * step) / 2, top = -(rows * step) / 2;
    list.forEach((id, i) => {
      targets[id * 2] = left + (i % columns) * step;
      targets[id * 2 + 1] = top + (firstRow + Math.floor(i / columns)) * step;
    });
  };

  if (view === 'timeline') {
    // Dated images by year, top to bottom, then undated ones in their own block.
    const { year } = points;
    const dated = ids.filter(i => year[i] > 0).sort((a, b) => year[a] - year[b]);
    const undated = ids.filter(i => !(year[i] > 0));
    const columns = Math.max(1, Math.ceil(Math.sqrt(n) / 2)); // fewer columns, taller layout
    const datedRows = Math.ceil(dated.length / columns), undatedRows = Math.ceil(undated.length / columns);
    const gap = datedRows && undatedRows ? Math.max(2, Math.round((datedRows + undatedRows) * 0.03)) : 0;
    const rows = datedRows + gap + undatedRows;
    place(dated, columns, 0, rows);
    place(undated, columns, datedRows + gap, rows);
    return targets;
  }

  const columns = Math.max(1, Math.ceil(Math.sqrt(n)));
  if (view === 'color' && points.hue) {
    // Hue runs left to right and lightness top to bottom. Near-gray images have no
    // meaningful hue, so they come first, on the left.
    const { hue, light, chroma } = points;
    const step = size * 1.1; // closer together, so the colors read as one picture
    const { columns, rows } = fullestGrid(n);
    const short = columns * rows - n; // the last few columns are one image shorter
    const before = (column) => column * rows - Math.max(0, column - (columns - short)); // images left of a column
    // Grays take whole columns, so the block stays a rectangle.
    ids.sort((a, b) => chroma[a] - chroma[b]);
    const grayCount = ids.filter(i => chroma[i] < MIN_CHROMA).length;
    const grayColumns = Math.min(columns, Math.round(grayCount / rows));
    const grays = ids.slice(0, before(grayColumns));
    const colors = ids.slice(grays.length).sort((a, b) => hue[a] - hue[b]);
    const left = -(columns * step) / 2, top = -(rows * step) / 2;
    const fill = (list, width, firstColumn, across) => {
      list.sort((a, b) => light[b] - light[a]);
      for (let row = 0; row * width < list.length; row++) {
        const line = list.slice(row * width, (row + 1) * width).sort((a, b) => across[a] - across[b]);
        line.forEach((id, i) => {
          targets[id * 2] = left + (firstColumn + i) * step;
          targets[id * 2 + 1] = top + row * step;
        });
      }
    };
    if (grayColumns) fill(grays, grayColumns, 0, chroma);
    // Bands a few columns wide keep the light-to-dark change smooth.
    const band = Math.max(1, Math.round(columns / 25));
    for (let c = grayColumns; c < columns; c += band) {
      const width = Math.min(band, columns - c);
      fill(colors.slice(before(c) - grays.length, before(c + width) - grays.length), width, c, hue);
    }
    return targets;
  }
  place(ids, columns, 0, Math.ceil(n / columns));
  return targets;
}

/* Images passing the hotspot, category, and range filters, as a mask with a
   `total`, or null when nothing is filtered. */
export function applyFilters(points, meta, { hotspot, categories, ranges, hideNoise }) {
  const chosen = Object.entries(categories).filter(([col, values]) => values?.size && meta?.categories[col]);
  const limits = Object.entries(ranges).filter(([col]) => meta?.numbers[col]);
  if (hotspot === null && !hideNoise && !chosen.length && !limits.length) return null;

  const { count, cluster } = points;
  const mask = new Uint8Array(count).fill(1);
  if (hideNoise) for (let i = 0; i < count; i++) if (cluster[i] === NOISE_CLUSTER) mask[i] = 0;
  if (hotspot !== null) for (let i = 0; i < count; i++) if (cluster[i] !== hotspot) mask[i] = 0;
  if (chosen.length) {
    // Selected values add up: an image passes if it has any one of them.
    const any = new Uint8Array(count);
    for (const [col, values] of chosen) {
      const { codes, values: names } = meta.categories[col];
      const wanted = names.map(name => values.has(name));
      for (let i = 0; i < codes.length; i++) if (wanted[codes[i]]) any[i] = 1;
    }
    for (let i = 0; i < count; i++) mask[i] &= any[i];
  }
  for (const [col, [min, max]] of limits) {
    const values = meta.numbers[col];
    for (let i = 0; i < count; i++) if (!(values[i] >= min && values[i] <= max)) mask[i] = 0;
  }
  let total = 0;
  for (let i = 0; i < count; i++) total += mask[i];
  mask.total = total;
  return mask;
}

/* Alpha and greyed-out flag per image. `years` is an optional [from, to]. */
export function appearance(view, points, mask, hideNoise, years) {
  const { count, cluster, year } = points;
  const alpha = new Uint8Array(count).fill(255);
  const grey = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    if (hideNoise && cluster[i] === NOISE_CLUSTER) {
      alpha[i] = 0;
    } else if (mask && !mask[i]) {
      alpha[i] = isMapView(view) ? 31 : 0;
      grey[i] = 1;
    } else if (years && !(year[i] >= years[0] && year[i] <= years[1])) {
      alpha[i] = 26;
      grey[i] = 1;
    }
  }
  return { alpha, grey };
}

/* Hue, lightness, and chroma (color strength) per image, for the Color view, from
   COLOR_SAMPLES x COLOR_SAMPLES pixels each. The hue is the one that covers the most
   ground, weighted by strength. Averaging the whole image instead would turn a
   painting in orange and blue gray. Measured in OKLab, which follows how colors look. */
export function colorKeys(rgba, count, columns) {
  const hue = new Float32Array(count), light = new Float32Array(count), chroma = new Float32Array(count);
  const linear = Float32Array.from({ length: 256 }, (_, v) => (
    v <= 10 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4
  ));
  const side = COLOR_SAMPLES, samples = side * side, strongest = samples / 4;
  const strengths = new Float32Array(samples);
  // Per hue bin: total strength and the sum of the color vectors in it.
  const weight = new Float32Array(HUE_BINS), sumX = new Float32Array(HUE_BINS), sumY = new Float32Array(HUE_BINS);
  const turn = (x, y) => (Math.atan2(y, x) / (2 * Math.PI) + 1) % 1;
  for (let i = 0; i < count; i++) {
    weight.fill(0); sumX.fill(0); sumY.fill(0);
    const corner = (Math.floor(i / columns) * side * columns + (i % columns)) * side;
    for (let k = 0; k < samples; k++) {
      const p = (corner + Math.floor(k / side) * columns * side + (k % side)) * 4;
      const r = linear[rgba[p]], g = linear[rgba[p + 1]], b = linear[rgba[p + 2]];
      const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
      const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
      const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
      const x = 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s;
      const y = 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s;
      light[i] += (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s) / samples;
      strengths[k] = Math.sqrt(x * x + y * y);
      const bin = Math.floor(turn(x, y) * HUE_BINS) % HUE_BINS;
      weight[bin] += strengths[k];
      sumX[bin] += x;
      sumY[bin] += y;
    }
    strengths.sort();
    for (let k = samples - strongest; k < samples; k++) chroma[i] += strengths[k] / strongest;
    let best = 0, most = -1;
    for (let bin = 0; bin < HUE_BINS; bin++) {
      const around = weight[bin] + (weight[(bin + 1) % HUE_BINS] + weight[(bin + HUE_BINS - 1) % HUE_BINS]) / 2;
      if (around > most) { most = around; best = bin; }
    }
    const next = (best + 1) % HUE_BINS, last = (best + HUE_BINS - 1) % HUE_BINS;
    // Start the wheel at pink, so that reds stay together on one side.
    hue[i] = (turn(sumX[best] + sumX[next] + sumX[last], sumY[best] + sumY[next] + sumY[last]) + 0.06) % 1;
  }
  return { hue, light, chroma };
}
