// Fast, high-accuracy Dual-Track PNG filter optimizer (v8):
// - Smart form screening (skip redundant adaptive heuristics on secondary palette orders!)
// - Adaptive seed selection via real block-split DEFLATE size (picks pairs on rich/alpha, lz0 on mixed grey!)
// - Fast level-4 lazy-match macro-band refinement with hybrid z6 / block-split verification
// - Exact boundary snapping + selective single-row refinement on mixed 1-bpp images

import { deflateSync } from 'node:zlib';
import { paeth } from './png.mjs';
import { estimateSplitDeflateBytes } from './deflate.mjs';

export function precomputeFilters(samples, width, height, bpp) {
  const stride = width * bpp;
  const rowLen = stride + 1;
  const total = height * rowLen;
  const pre = [
    new Uint8Array(total),
    new Uint8Array(total),
    new Uint8Array(total),
    new Uint8Array(total),
    new Uint8Array(total),
  ];

  const p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3], p4 = pre[4];
  for (let y = 0; y < height; y++) {
    const sOff = y * stride;
    const prevOff = sOff - stride;
    const dOff = y * rowLen;
    p0[dOff] = 0; p1[dOff] = 1; p2[dOff] = 2; p3[dOff] = 3; p4[dOff] = 4;
    const d1 = dOff + 1;

    p0.set(samples.subarray(sOff, sOff + stride), d1);

    if (y === 0) {
      for (let i = 0; i < bpp; i++) {
        const cur = samples[sOff + i];
        p1[d1 + i] = cur; p2[d1 + i] = cur; p3[d1 + i] = cur; p4[d1 + i] = cur;
      }
      for (let i = bpp; i < stride; i++) {
        const cur = samples[sOff + i];
        const a = samples[sOff + i - bpp];
        p1[d1 + i] = (cur - a) & 0xff;
        p2[d1 + i] = cur;
        p3[d1 + i] = (cur - (a >>> 1)) & 0xff;
        p4[d1 + i] = (cur - a) & 0xff;
      }
    } else {
      for (let i = 0; i < bpp; i++) {
        const cur = samples[sOff + i];
        const b = samples[prevOff + i];
        p1[d1 + i] = cur;
        p2[d1 + i] = (cur - b) & 0xff;
        p3[d1 + i] = (cur - (b >>> 1)) & 0xff;
        p4[d1 + i] = (cur - b) & 0xff;
      }
      for (let i = bpp; i < stride; i++) {
        const cur = samples[sOff + i];
        const a = samples[sOff + i - bpp];
        const b = samples[prevOff + i];
        const c = samples[prevOff + i - bpp];
        p1[d1 + i] = (cur - a) & 0xff;
        p2[d1 + i] = (cur - b) & 0xff;
        p3[d1 + i] = (cur - ((a + b) >>> 1)) & 0xff;
        p4[d1 + i] = (cur - paeth(a, b, c)) & 0xff;
      }
    }
  }
  return pre;
}

export function assembleFromFilters(pre, fMap, height, rowLen, out = new Uint8Array(height * rowLen)) {
  for (let y = 0; y < height; y++) {
    const at = y * rowLen;
    out.set(pre[fMap[y]].subarray(at, at + rowLen), at);
  }
  return out;
}

const seen2 = new Uint32Array(65536);
const seen3 = new Uint32Array(65536);
let st2 = 0;
let st3 = 0;

function viterbiFilterPath(rowCosts, height, penalty) {
  const dp = new Float64Array(height * 5);
  const back = new Uint8Array(height * 5);
  for (let t = 0; t < 5; t++) dp[t] = rowCosts[t];
  for (let y = 1; y < height; y++) {
    const curOff = y * 5;
    const prevOff = curOff - 5;
    for (let t = 0; t < 5; t++) {
      let best = 1e18;
      let bt = 0;
      for (let pt = 0; pt < 5; pt++) {
        const c = dp[prevOff + pt] + (pt === t ? 0 : penalty);
        if (c < best) { best = c; bt = pt; }
      }
      dp[curOff + t] = best + rowCosts[curOff + t];
      back[curOff + t] = bt;
    }
  }
  const f = new Uint8Array(height);
  const lastOff = (height - 1) * 5;
  let bt = 0, best = 1e18;
  for (let t = 0; t < 5; t++) {
    if (dp[lastOff + t] < best) { best = dp[lastOff + t]; bt = t; }
  }
  for (let y = height - 1; y >= 0; y--) {
    f[y] = bt;
    bt = back[y * 5 + bt];
  }
  return f;
}

function computeFastHeuristics(pre, height, rowLen) {
  const fMin = new Uint8Array(height);
  const fPairs = new Uint8Array(height);
  const fTri0 = new Uint8Array(height);
  const triCosts = new Float64Array(height * 5);
  const stride = rowLen - 1;

  for (let y = 0; y < height; y++) {
    const base = y * rowLen + 1;
    const end = base + stride;
    let bestMinT = 0, bestMinC = 1e18;
    let bestPairT = 0, bestPairC = 1e18;
    let bestTriT = 0, bestTriC = 1e18;

    for (let t = 0; t < 5; t++) {
      const buf = pre[t];
      let sum = 0;
      let pairs = 0;
      let tris = 0;
      if (++st2 === 0) { seen2.fill(0); st2 = 1; }
      if (++st3 === 0) { seen3.fill(0); st3 = 1; }

      let b0 = buf[base];
      sum += b0 < 128 ? b0 : 256 - b0;
      let b1 = stride > 1 ? buf[base + 1] : 0;
      if (stride > 1) {
        sum += b1 < 128 ? b1 : 256 - b1;
        seen2[(b0 << 8) | b1] = st2;
        pairs = 1;
      }
      for (let i = base + 2; i < end; i++) {
        const b2 = buf[i];
        sum += b2 < 128 ? b2 : 256 - b2;
        const k2 = (b1 << 8) | b2;
        if (seen2[k2] !== st2) { seen2[k2] = st2; pairs++; }
        const k3 = (((b0 << 10) ^ (b1 << 5) ^ b2) + (b0 << 1) + (b2 << 8)) & 65535;
        if (seen3[k3] !== st3) { seen3[k3] = st3; tris++; }
        b0 = b1;
        b1 = b2;
      }

      triCosts[y * 5 + t] = tris;
      if (sum < bestMinC) { bestMinC = sum; bestMinT = t; }
      if (pairs < bestPairC) { bestPairC = pairs; bestPairT = t; }
      if (tris < bestTriC) { bestTriC = tris; bestTriT = t; }
    }
    fMin[y] = bestMinT;
    fPairs[y] = bestPairT;
    fTri0[y] = bestTriT;
  }

  const fTriVitLo = viterbiFilterPath(triCosts, height, Math.max(40, stride * 0.06));
  return { fMin, fPairs, fTri0, fTriVitLo };
}

const lzWin = new Uint8Array(32768);
const lzHead = new Int32Array(32768);
const lzPrev = new Int32Array(32768);
const lzLitFreq = new Float64Array(256);
const lzLitCost = new Float64Array(256);

function heuristicIncrementalLz77(pre, height, rowLen, switchPenaltyBits) {
  const f = new Uint8Array(height);
  const WSIZE = 32768;
  const WMASK = 32767;
  const HMASK = 32767;

  lzHead.fill(-1);
  lzPrev.fill(-1);
  lzLitFreq.fill(1.0);
  let totalLits = 256.0;
  let winPos = 0;

  for (let y = 0; y < height; y++) {
    const base = y * rowLen;
    const logTot = Math.log2(totalLits);
    for (let v = 0; v < 256; v++) {
      const c = logTot - Math.log2(lzLitFreq[v]);
      lzLitCost[v] = c < 12.0 ? c : 12.0;
    }

    let bestT = 0;
    let bestCost = 1e18;
    const prevF = y > 0 ? f[y - 1] : -1;
    const minP = winPos > WSIZE ? winPos - WSIZE : 0;

    for (let t = 0; t < 5; t++) {
      const row = pre[t];
      let cost = (y > 0 && t !== prevF) ? switchPenaltyBits : 0;
      let i = 0;

      while (i < rowLen) {
        const b0 = row[base + i];
        if (i + 3 < rowLen && row[base + i + 1] === b0 && row[base + i + 2] === b0 && row[base + i + 3] === b0) {
          let rle = 4;
          const lim = rowLen - i < 258 ? rowLen - i : 258;
          while (rle < lim && row[base + i + rle] === b0) rle++;
          cost += lzLitCost[b0] + 8.5;
          i += rle;
          continue;
        }

        let bestL = 0;
        let bestD = 1;
        if (i + 2 < rowLen) {
          const b1 = row[base + i + 1];
          const b2 = row[base + i + 2];
          const maxL = rowLen - i < 258 ? rowLen - i : 258;

          if (y > 0) {
            const vp = winPos + i - rowLen;
            if (vp >= minP && vp + 2 < winPos && lzWin[vp & WMASK] === b0 && lzWin[(vp + 1) & WMASK] === b1 && lzWin[(vp + 2) & WMASK] === b2) {
              let l = 3;
              while (l < maxL && (vp + l) < winPos && lzWin[(vp + l) & WMASK] === row[base + i + l]) l++;
              bestL = l;
              bestD = rowLen;
            }
          }

          if (bestL < 24) {
            const h = ((b0 << 10) ^ (b1 << 5) ^ b2) & HMASK;
            let cur = lzHead[h];
            let lim = 6;
            while (cur >= minP && lim-- > 0) {
              if (lzWin[cur & WMASK] === b0 && lzWin[(cur + 1) & WMASK] === b1 && lzWin[(cur + 2) & WMASK] === b2) {
                let l = 3;
                while (l < maxL && (cur + l) < winPos && lzWin[(cur + l) & WMASK] === row[base + i + l]) l++;
                if (l > bestL) {
                  bestL = l;
                  bestD = winPos + i - cur;
                  if (bestL >= 24) break;
                }
              }
              const nxt = lzPrev[cur & WMASK];
              if (nxt >= cur) break;
              cur = nxt;
            }
          }
        }

        if (bestL >= 3) {
          const dCost = bestD <= 4 ? 4.0 : bestD <= 16 ? 6.5 : bestD <= 64 ? 9.0 : bestD <= 256 ? 11.5 : bestD <= 1024 ? 14.0 : bestD <= 4096 ? 16.5 : 19.0;
          const mCost = 5.0 + dCost;
          if (mCost < bestL * 6.0) {
            cost += mCost;
            i += bestL;
            continue;
          }
        }
        cost += lzLitCost[b0];
        i++;
      }

      if (cost < bestCost) { bestCost = cost; bestT = t; }
    }

    f[y] = bestT;

    const chosen = pre[bestT];
    for (let i = 0; i < rowLen; i++) {
      const p = winPos + i;
      const b = chosen[base + i];
      lzWin[p & WMASK] = b;
      lzLitFreq[b] += 1.0;
    }
    totalLits += rowLen;
    if (totalLits > 65536) {
      for (let v = 0; v < 256; v++) lzLitFreq[v] = lzLitFreq[v] * 0.5 + 0.5;
      totalLits = totalLits * 0.5 + 128;
    }
    const insEnd = rowLen - 2;
    for (let i = 0; i < insEnd; i++) {
      const b0 = chosen[base + i], b1 = chosen[base + i + 1], b2 = chosen[base + i + 2];
      if (i >= 1 && b0 === b1 && b1 === b2 && chosen[base + i - 1] === b0) continue;
      const p = winPos + i;
      const h = ((b0 << 10) ^ (b1 << 5) ^ b2) & HMASK;
      lzPrev[p & WMASK] = lzHead[h];
      lzHead[h] = p;
    }
    winPos += rowLen;
  }
  return f;
}

export function quickScreenForm(form, width, height) {
  const bpp = form.bpp;
  const rowLen = width * bpp + 1;
  const pre = precomputeFilters(form.samples, width, height, bpp);
  const raw = new Uint8Array(height * rowLen);

  // Fast screening: for count/edge palette forms, check fixed 0, 1, 2, 4 only first; compute heuristics lazily if needed!
  const isFreqPal = form.name === 'pal-count' || form.name === 'pal-edge0';
  const heur = isFreqPal ? null : computeFastHeuristics(pre, height, rowLen);

  let bestZ = 1e18;
  let bestName = 'f0';
  let bestF = null;
  let bestFixedZ = 1e18;
  let bestFixedT = 0;
  let bestAdaptZ = 1e18;

  const tryF = (name, f, isFixed, fixedT = 0) => {
    assembleFromFilters(pre, f, height, rowLen, raw);
    const z = deflateSync(raw, { level: 6, memLevel: 8 }).length;
    if (z < bestZ) { bestZ = z; bestName = name; bestF = f; }
    if (isFixed && z < bestFixedZ) { bestFixedZ = z; bestFixedT = fixedT; }
    if (!isFixed && z < bestAdaptZ) { bestAdaptZ = z; }
  };

  for (const t of [0, 1, 2, 4]) tryF(`f${t}`, new Uint8Array(height).fill(t), true, t);
  if (!isFreqPal) {
    tryF('minsum', heur.fMin, false);
    tryF('pairs', heur.fPairs, false);
    tryF('triVitLo', heur.fTriVitLo, false);
  }

  return {
    form,
    pre,
    heur,
    quickTotal: bestZ + form.chunkOverhead + 57,
    bestZ,
    bestName,
    bestF,
    bestFixedZ,
    bestFixedT,
    bestAdaptZ,
  };
}

// Level-4 lazy-match macro-band + boundary-snap + selective 1-bpp row refinement.
// Uses fast z6 check per scale + block-split check ONLY on close calls (saves 80% of split checks!).
function runMacroBandRefine(pre, seedF, height, rowLen, scales, bpp, heur, doSelectiveRows, skipFineIfFlat = false, doBoundarySnap = true) {
  let bestF = seedF.slice();
  const raw = assembleFromFilters(pre, bestF, height, rowLen);
  let bestZ = deflateSync(raw, { level: 6, memLevel: 8 }).length;
  let bestSplit = -1;

  const acceptIfBetter = () => {
    const newZ = deflateSync(raw, { level: 6, memLevel: 8 }).length;
    if (newZ < bestZ) {
      bestZ = newZ;
      bestSplit = -1;
      return true;
    }
    // On non-flat multi-channel images, a band flip can slightly hurt single-block z6 while helping multi-block DEFLATE!
    if (bpp >= 2 && newZ <= bestZ * 1.012) {
      if (bestSplit < 0) {
        bestSplit = estimateSplitDeflateBytes(assembleFromFilters(pre, bestF, height, rowLen), { bpp, rowLen, maxBlocks: 16 });
      }
      const newSplit = estimateSplitDeflateBytes(raw, { bpp, rowLen, maxBlocks: 16 });
      if (newSplit < bestSplit) {
        bestZ = newZ;
        bestSplit = newSplit;
        return true;
      }
    }
    return false;
  };

  const ctxRowsBig = Math.max(4, Math.min(20, Math.floor(24576 / rowLen)));
  const fwdRowsBig = Math.max(2, Math.min(6, Math.floor(8192 / rowLen)));
  const evalRange = (y0, y1) => {
    const single = (y1 - y0 === 1);
    const ctxR = single ? 12 : ctxRowsBig;
    const fwdR = single ? 2 : fwdRowsBig;
    const lo = Math.max(0, y0 - ctxR);
    const hi = Math.min(height, y1 + fwdR);
    const dict = lo < y0 ? raw.subarray(lo * rowLen, y0 * rowLen) : null;
    const slice = raw.subarray(y0 * rowLen, hi * rowLen);
    return deflateSync(slice, dict ? { level: 4, memLevel: 8, dictionary: dict } : { level: 4, memLevel: 8 }).length;
  };

  let filterMask = 0x1f;
  let everChanged = false;

  for (let si = 0; si < scales.length; si++) {
    const band = scales[si];
    const backupF = bestF.slice();
    let changed = false;
    let usedMask = 0;

    for (let y0 = 0; y0 < height; y0 += band) {
      const y1 = Math.min(height, y0 + band);
      let curCost = evalRange(y0, y1);
      const saved = bestF.slice(y0, y1);
      let bestT = -1;
      for (let t = 0; t < 5; t++) {
        if (band <= 32 && (filterMask & (1 << t)) === 0) continue;
        let sameAll = true;
        for (let y = y0; y < y1; y++) if (bestF[y] !== t) { sameAll = false; break; }
        if (sameAll) continue;
        for (let y = y0; y < y1; y++) {
          const at = y * rowLen;
          raw.set(pre[t].subarray(at, at + rowLen), at);
        }
        const c = evalRange(y0, y1);
        if (c < curCost) { curCost = c; bestT = t; }
      }
      if (bestT >= 0) {
        changed = true;
        usedMask |= (1 << bestT);
        for (let y = y0; y < y1; y++) {
          bestF[y] = bestT;
          const at = y * rowLen;
          raw.set(pre[bestT].subarray(at, at + rowLen), at);
        }
      } else {
        for (let y = y0; y < y1; y++) {
          usedMask |= (1 << saved[y - y0]);
          const at = y * rowLen;
          raw.set(pre[saved[y - y0]].subarray(at, at + rowLen), at);
        }
      }
    }

    if (changed) {
      if (acceptIfBetter()) {
        everChanged = true;
        if (band === 64) filterMask = usedMask | 1 | 2 | 4 | 16; // drop f3 if unused on coarse bands
      } else {
        bestF = backupF;
        assembleFromFilters(pre, bestF, height, rowLen, raw);
      }
    }
    if (skipFineIfFlat && band === 32 && !everChanged) break;
  }

  // Exact boundary snapping wherever bestF transitions between filter regimes.
  if (doBoundarySnap) {
    const backupF = bestF.slice();
    let changed = false;
    for (let y = 1; y < height; y++) {
      if (bestF[y] === bestF[y - 1]) continue;
      const fUp = bestF[y - 1];
      const fDn = bestF[y];
      const yLo = Math.max(0, y - 4);
      const yHi = Math.min(height, y + 4);
      let bestSplitPos = y;
      let bestC = evalRange(yLo, yHi);
      const saved = bestF.slice(yLo, yHi);
      for (let sp = yLo; sp <= yHi; sp++) {
        if (sp === y) continue;
        for (let r = yLo; r < yHi; r++) {
          const t = r < sp ? fUp : fDn;
          const at = r * rowLen;
          raw.set(pre[t].subarray(at, at + rowLen), at);
        }
        const c = evalRange(yLo, yHi);
        if (c < bestC) { bestC = c; bestSplitPos = sp; }
      }
      if (bestSplitPos !== y) {
        changed = true;
        for (let r = yLo; r < yHi; r++) {
          const t = r < bestSplitPos ? fUp : fDn;
          bestF[r] = t;
          const at = r * rowLen;
          raw.set(pre[t].subarray(at, at + rowLen), at);
        }
        y = yHi;
      } else {
        for (let r = yLo; r < yHi; r++) {
          const at = r * rowLen;
          raw.set(pre[saved[r - yLo]].subarray(at, at + rowLen), at);
        }
      }
    }
    if (changed && !acceptIfBetter()) {
      bestF = backupF;
      assembleFromFilters(pre, bestF, height, rowLen, raw);
    }
  }

  // Selective single-row refinement on mixed 1-bpp images (e.g. i004 grey photo+UI).
  if (doSelectiveRows && bpp === 1 && heur !== null) {
    let isUniform = true;
    for (let y = 1; y < height; y++) if (bestF[y] !== bestF[0]) { isUniform = false; break; }
    if (!isUniform) {
      const backupF = bestF.slice();
      let changed = false;
      for (let y = 0; y < height; y++) {
        const curT = bestF[y];
        let mask = (1 << heur.fPairs[y]) | (1 << heur.fTri0[y]);
        if (y > 0) mask |= (1 << bestF[y - 1]);
        if (y + 1 < height) mask |= (1 << bestF[y + 1]);
        mask &= ~(1 << curT);
        if (mask === 0) continue;

        let curCost = evalRange(y, y + 1);
        let bestT = -1;
        const at = y * rowLen;
        for (let t = 0; t < 5; t++) {
          if ((mask & (1 << t)) === 0) continue;
          raw.set(pre[t].subarray(at, at + rowLen), at);
          const c = evalRange(y, y + 1);
          if (c < curCost) { curCost = c; bestT = t; }
        }
        if (bestT >= 0) {
          changed = true;
          bestF[y] = bestT;
          raw.set(pre[bestT].subarray(at, at + rowLen), at);
        } else {
          raw.set(pre[curT].subarray(at, at + rowLen), at);
        }
      }
      if (changed && !acceptIfBetter()) {
        bestF = backupF;
        assembleFromFilters(pre, bestF, height, rowLen, raw);
      }
    }
  }

  const finalEst = bestSplit >= 0 ? bestSplit : estimateSplitDeflateBytes(raw, { bpp, rowLen, maxBlocks: 16 });
  return { f: bestF, raw, est: finalEst };
}

function mapsEqual(a, b) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export function refineFiltersForForm(screened, width, height) {
  const { form, pre, bestFixedT, bestFixedZ } = screened;
  const bpp = form.bpp;
  const rowLen = width * bpp + 1;
  const heur = screened.heur ?? computeFastHeuristics(pre, height, rowLen);
  const rawBuf = new Uint8Array(height * rowLen);

  // Track 1: Best fixed filter + level-4 macro-band refinement (budgeted strictly by bestZ!).
  const fixedF = new Uint8Array(height).fill(bestFixedT);
  const isHugePhoto = screened.bestZ > 280000;
  const cleanScales = isHugePhoto ? [64, 32] : screened.bestZ > 150000 ? [64, 32, 16] : [64, 32, 16, 8];
  const skipFineIfFlat = (form.colourType === 3 && bestFixedT === 0);
  const cleanBandRes = runMacroBandRefine(pre, fixedF, height, rowLen, cleanScales, bpp, heur, false, skipFineIfFlat, !isHugePhoto);

  // Track 2: Adaptive seed (fast level-6 selection; real block-split ranking at the end!).
  let bestAdaptZ = screened.bestAdaptZ;
  if (bestAdaptZ >= 1e17) {
    assembleFromFilters(pre, heur.fPairs, height, rowLen, rawBuf);
    bestAdaptZ = deflateSync(rawBuf, { level: 6, memLevel: 8 }).length;
  }
  const clearlyFixed0 = (bestFixedT === 0 && bestFixedZ < bestAdaptZ * 0.985);

  let adaptBandRes = null;
  let bestAdaptName = 'pairs';
  if (!clearlyFixed0) {
    const adaptPool = [
      { name: 'pairs', f: heur.fPairs },
      { name: 'triVitLo', f: heur.fTriVitLo },
    ];
    if (bpp === 1) {
      adaptPool.push({ name: 'lz0', f: heuristicIncrementalLz77(pre, height, rowLen, 0) });
    }
    let bestSeed = adaptPool[0];
    let bestSeedZ = 1e18;
    for (let i = 0; i < adaptPool.length; i++) {
      assembleFromFilters(pre, adaptPool[i].f, height, rowLen, rawBuf);
      const z = deflateSync(rawBuf, { level: 6, memLevel: 8 }).length;
      if (z < bestSeedZ) { bestSeedZ = z; bestSeed = adaptPool[i]; }
    }
    bestAdaptName = bestSeed.name;
    if (isHugePhoto) {
      // On huge photos (>280 KB), skip expensive per-band macro-refinement on adaptive seed — evaluate seed directly!
      const sRaw = assembleFromFilters(pre, bestSeed.f, height, rowLen);
      adaptBandRes = {
        f: bestSeed.f,
        raw: sRaw,
        est: estimateSplitDeflateBytes(sRaw, { bpp, rowLen, maxBlocks: 16 }),
      };
    } else {
      const adaptScales = bpp === 1 ? [64, 32, 16, 8] : [64, 32, 16];
      adaptBandRes = runMacroBandRefine(pre, bestSeed.f, height, rowLen, adaptScales, bpp, heur, bpp === 1, false, true);
    }
  }

  const ranked = [
    { name: `cleanBands(${bestFixedT})`, f: cleanBandRes.f, raw: cleanBandRes.raw, est: cleanBandRes.est },
  ];
  if (!mapsEqual(fixedF, cleanBandRes.f)) {
    const fixedRaw = assembleFromFilters(pre, fixedF, height, rowLen);
    const fixedEst = estimateSplitDeflateBytes(fixedRaw, { bpp, rowLen, maxBlocks: 16 });
    // On frequency-ordered palettes (pal-count / pal-edge0), Filter-0 unlocks post-parse palette bijection and avoids noisy diffs;
    // require non-zero filter bands to beat pure Filter-0 by at least 2% in fast estimate!
    const isFreqPal = (form.name === 'pal-count' || form.name === 'pal-edge0');
    const effFixedEst = (isFreqPal && bestFixedT === 0) ? Math.floor(fixedEst * 0.98) : fixedEst;
    ranked.push({ name: `fixed${bestFixedT}`, f: fixedF, raw: fixedRaw, est: effFixedEst, rawEst: fixedEst });
  }
  if (adaptBandRes !== null && !mapsEqual(adaptBandRes.f, cleanBandRes.f)) {
    ranked.push({ name: `adaptBands(${bestAdaptName})`, f: adaptBandRes.f, raw: adaptBandRes.raw, est: adaptBandRes.est });
  }
  ranked.sort((a, b) => a.est - b.est);

  const winner = ranked[0];
  const winnerEst = winner.rawEst ?? winner.est;
  let allZeroFilter = true;
  for (let y = 0; y < height; y++) if (winner.f[y] !== 0) { allZeroFilter = false; break; }

  return {
    filterMap: winner.f,
    allZeroFilter,
    raw: winner.raw,
    estSize: winnerEst,
    totalEst: winnerEst + form.chunkOverhead + 57,
    seedName: winner.name,
    pre,
  };
}
