// Colour-type analysis, single-colour tRNS key detection, and optimized palette orderings.

function wordsOf(rgba) {
  const buf = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(buf.buffer, buf.byteOffset, buf.length >>> 2);
}

export function analyseImage(rgba, width, height) {
  const n = width * height;
  const u32 = wordsOf(rgba);
  let opaque = true;
  let grey = true;
  const counts = new Map();
  let many = false;

  for (let i = 0, d = 0; i < n; i++, d += 4) {
    const r = rgba[d], g = rgba[d + 1], b = rgba[d + 2], a = rgba[d + 3];
    if (a !== 255) opaque = false;
    if (r !== g || r !== b) grey = false;
    if (!many) {
      const w = u32[i];
      const prev = counts.get(w);
      if (prev === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(w, 1);
      } else {
        counts.set(w, prev + 1);
      }
    }
  }

  let colours = null;
  if (!many) {
    colours = [];
    const tmpU32 = new Uint32Array(1);
    const tmpU8 = new Uint8Array(tmpU32.buffer);
    for (const [word, count] of counts) {
      tmpU32[0] = word;
      colours.push({
        r: tmpU8[0], g: tmpU8[1], b: tmpU8[2], a: tmpU8[3],
        word,
        count,
        edgeCount: 0,
      });
    }
    // Count left/right border frequencies (for Filter-0 index-0 alignment).
    const cMap = new Map();
    for (let i = 0; i < colours.length; i++) cMap.set(colours[i].word, i);
    for (let y = 0; y < height; y++) {
      const iL = cMap.get(u32[y * width]);
      const iR = cMap.get(u32[y * width + width - 1]);
      colours[iL].edgeCount += 2;
      colours[iR].edgeCount += 1;
    }
  }

  return { opaque, grey, colours, u32 };
}

function findTransparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return -1;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return -1;
  }
  if (key === -1) return -1;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return -1;
  }
  return key;
}

function extractSamples(rgba, ct) {
  if (ct === 6) return rgba;
  const n = rgba.length >>> 2;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  if (ct === 0) {
    for (let i = 0, d = 0; i < n; i++, d += 4) out[i] = rgba[d];
  } else if (ct === 4) {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 2) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    }
  } else {
    for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += 3) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

function buildPaletteForm(u32, ordered, name) {
  const k = ordered.length;
  const index = new Map();
  const plte = new Uint8Array(k * 3);
  let transEnd = 0;
  for (let i = 0; i < k; i++) {
    const c = ordered[i];
    index.set(c.word, i);
    plte[i * 3] = c.r;
    plte[i * 3 + 1] = c.g;
    plte[i * 3 + 2] = c.b;
    if (c.a !== 255) transEnd = i + 1;
  }
  let trns = null;
  if (transEnd > 0) {
    trns = new Uint8Array(transEnd);
    for (let i = 0; i < transEnd; i++) trns[i] = ordered[i].a;
  }
  const n = u32.length;
  const samples = new Uint8Array(n);
  for (let i = 0; i < n; i++) samples[i] = index.get(u32[i]);
  return {
    name,
    colourType: 3,
    bpp: 1,
    samples,
    plte,
    trns,
    chunkOverhead: 12 + plte.length + (trns ? 12 + trns.length : 0),
  };
}

// Compute spatial co-occurrence matrix for <= 256 colours and return Zeng-Pinho + 2-opt MLA order.
function spatialPaletteOrder(u32, width, height, colours) {
  const k = colours.length;
  // Separate transparent (a < 255) and opaque (a === 255) so tRNS stays minimal.
  const trans = [];
  const opaq = [];
  for (let i = 0; i < k; i++) {
    if (colours[i].a < 255) trans.push(colours[i]);
    else opaq.push(colours[i]);
  }
  trans.sort((x, y) => x.a - y.a || y.count - x.count || x.word - y.word);
  if (opaq.length <= 2) {
    opaq.sort((x, y) => y.count - x.count || x.word - y.word);
    return trans.concat(opaq);
  }

  // Index all colours in canonical word order for deterministic co-occurrence.
  opaq.sort((x, y) => y.count - x.count || x.word - y.word);
  const m = opaq.length;
  const idMap = new Map();
  for (let i = 0; i < m; i++) idMap.set(opaq[i].word, i);

  const co = new Float64Array(m * m);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const a = idMap.get(u32[row + x]);
      if (a === undefined) continue;
      if (x + 1 < width) {
        const b = idMap.get(u32[row + x + 1]);
        if (b !== undefined && b !== a) {
          co[a * m + b] += 2;
          co[b * m + a] += 2;
        }
      }
      if (y + 1 < height) {
        const b = idMap.get(u32[row + width + x]);
        if (b !== undefined && b !== a) {
          co[a * m + b] += 1;
          co[b * m + a] += 1;
        }
      }
    }
  }

  // Zeng greedy double-ended placement.
  let bestU = 0, bestV = 1, bestW = -1;
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const w = co[i * m + j];
      if (w > bestW) { bestW = w; bestU = i; bestV = j; }
    }
  }
  const used = new Uint8Array(m);
  const seq = [bestU, bestV];
  used[bestU] = 1;
  used[bestV] = 1;

  while (seq.length < m) {
    const len = seq.length;
    let bestC = -1;
    let bestSide = 0; // 0 = left, 1 = right
    let bestScore = -1;
    for (let c = 0; c < m; c++) {
      if (used[c]) continue;
      const base = c * m;
      let sL = 0, sR = 0;
      for (let p = 0; p < len; p++) {
        const w = co[base + seq[p]];
        if (w === 0) continue;
        sL += w / (p + 1);
        sR += w / (len - p);
      }
      if (sL > bestScore) { bestScore = sL; bestC = c; bestSide = 0; }
      if (sR > bestScore) { bestScore = sR; bestC = c; bestSide = 1; }
    }
    used[bestC] = 1;
    if (bestSide === 0) seq.unshift(bestC);
    else seq.push(bestC);
  }

  // Local swap refinement minimizing sum co[i,j] * log2(1 + |pos[i] - pos[j]|).
  const logTbl = new Float64Array(m + 1);
  for (let d = 1; d <= m; d++) logTbl[d] = Math.log2(1 + d);
  const order = Int32Array.from(seq);
  const pos = new Int32Array(m);
  for (let i = 0; i < m; i++) pos[order[i]] = i;

  // Build adjacency list of non-zero co-occurrences for fast swap delta.
  const adjIdx = Array.from({ length: m }, () => []);
  const adjW = Array.from({ length: m }, () => []);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < m; j++) {
      const w = co[i * m + j];
      if (w > 0) { adjIdx[i].push(j); adjW[i].push(w); }
    }
  }

  const maxPasses = m <= 64 ? 8 : 3;
  for (let pass = 0; pass < maxPasses; pass++) {
    let improved = false;
    for (let i = 0; i < m; i++) {
      const u = order[i];
      const uAdj = adjIdx[u], uW = adjW[u];
      for (let j = i + 1; j < m; j++) {
        const v = order[j];
        const vAdj = adjIdx[v], vW = adjW[v];
        let delta = 0;
        for (let t = 0; t < uAdj.length; t++) {
          const nb = uAdj[t];
          if (nb === v) continue;
          const pNb = pos[nb];
          const oldD = i > pNb ? i - pNb : pNb - i;
          const newD = j > pNb ? j - pNb : pNb - j;
          delta += uW[t] * (logTbl[newD] - logTbl[oldD]);
        }
        for (let t = 0; t < vAdj.length; t++) {
          const nb = vAdj[t];
          if (nb === u) continue;
          const pNb = pos[nb];
          const oldD = j > pNb ? j - pNb : pNb - j;
          const newD = i > pNb ? i - pNb : pNb - i;
          delta += vW[t] * (logTbl[newD] - logTbl[oldD]);
        }
        if (delta < -1e-9) {
          order[i] = v;
          order[j] = u;
          pos[v] = i;
          pos[u] = j;
          improved = true;
          break;
        }
      }
    }
    if (!improved) break;
  }

  // Flip sequence so the higher-edge/frequency end is at index 0 (helps Filter 0 / Filter 1).
  if (opaq[order[m - 1]].count > opaq[order[0]].count) {
    order.reverse();
  }
  const out = trans.slice();
  for (let i = 0; i < m; i++) out.push(opaq[order[i]]);
  return out;
}

export function buildCandidateForms(rgba, width, height) {
  const { opaque, grey, colours, u32 } = analyseImage(rgba, width, height);
  const forms = [];
  const lum = (c) => 299 * c.r + 587 * c.g + 114 * c.b;

  if (colours !== null && (!grey || !opaque || colours.length <= 64)) {
    // 1. Frequency descending (transparent first, then count desc).
    const byCount = colours.slice().sort((x, y) => {
      const ta = x.a === 255 ? 1 : 0, tb = y.a === 255 ? 1 : 0;
      if (ta !== tb) return ta - tb;
      if (ta === 0 && x.a !== y.a) return x.a - y.a;
      return y.count - x.count || x.word - y.word;
    });
    forms.push(buildPaletteForm(u32, byCount, 'pal-count'));

    // 2. Edge-0 frequency descending (only if opaque and dominant edge colour != dominant total colour).
    if (opaque && colours.length > 1) {
      let bestEdge = byCount[0];
      for (let i = 1; i < byCount.length; i++) {
        if (byCount[i].edgeCount > bestEdge.edgeCount) bestEdge = byCount[i];
      }
      if (bestEdge !== byCount[0]) {
        const edgeFirst = [bestEdge, ...byCount.filter((c) => c !== bestEdge)];
        forms.push(buildPaletteForm(u32, edgeFirst, 'pal-edge0'));
      }
    }

    // 3. Luminance order (only when not purely grey, since ct=0 already has natural luminance).
    if (!grey) {
      const byLum = colours.slice().sort((x, y) => {
        const ta = x.a === 255 ? 1 : 0, tb = y.a === 255 ? 1 : 0;
        if (ta !== tb) return ta - tb;
        if (ta === 0 && x.a !== y.a) return x.a - y.a;
        return lum(x) - lum(y) || x.word - y.word;
      });
      forms.push(buildPaletteForm(u32, byLum, 'pal-lum'));
    }

    // 4. Spatial co-occurrence (Zeng + 2-opt MLA) when palette is non-trivial.
    if (colours.length >= 4 && !grey) {
      const bySpatial = spatialPaletteOrder(u32, width, height, colours);
      forms.push(buildPaletteForm(u32, bySpatial, 'pal-spatial'));
    }

    if (!grey) return forms;
  }

  const key = opaque ? -1 : findTransparentKey(rgba, grey);
  let ct;
  let trns = null;
  if (grey) {
    ct = (opaque || key !== -1) ? 0 : 4;
    if (key !== -1) trns = Uint8Array.of(0, key);
  } else {
    ct = (opaque || key !== -1) ? 2 : 6;
    if (key !== -1) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = ct === 0 ? 1 : ct === 4 ? 2 : ct === 2 ? 3 : 4;
  forms.push({
    name: `ct${ct}${trns ? '+tRNS' : ''}`,
    colourType: ct,
    bpp,
    samples: extractSamples(rgba, ct),
    plte: null,
    trns,
    chunkOverhead: trns ? 12 + trns.length : 0,
  });
  return forms;
}
