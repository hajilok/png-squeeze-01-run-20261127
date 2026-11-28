// High-speed pure-JS deterministic Optimal DEFLATE encoder (v8):
// - Zero-sublen direct Pareto match finder with O(1) skipped core inside long >520B runs
// - Int32 fixed-point (1/64-bit) optimal LZ77 DP with 100%-EXACT Pareto-Frontier 258-Jump (period-1 & period-bpp)
// - NO lossy ml>=24 heuristic skipping -> full optimal DP accuracy!
// - Fast entropy-proxy FindMinimum block splitting with fine incremental sweep
// - Empirical-entropy initialization + Zopfli adaptive basin-kick schedule + exact-integer Package-Merge polish
// - Exact Package-Merge (15 & 7 bits) + Exact RLE DP (16/17/18) + multi-threshold RLE smoothing + Kraft-valid DeflOpt
// - Zero-cost post-parse Filter-0 palette literal-frequency permutation

import { constants, deflateSync } from 'node:zlib';
import { adler32 } from './png.mjs';
import {
  getWasmEngine,
  WORK_BYTES,
  OFF_DIST_SYM_LO,
  OFF_DIST_SYM_HI,
  OFF_LL_COST,
  OFF_LEN_COST,
  OFF_DSYM_COST,
  OFF_SPARSE_LENS,
  OFF_FAST_SPARSE,
} from './wasm.mjs';

// ---------------------------------------------------------------- RFC 1951 tables

const LEN_BASE = new Int32Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]);
const LEN_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]);

const DIST_BASE = new Int32Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]);
const DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);

const CL_ORDER = new Uint8Array([16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]);

const LEN_TO_SYM = new Uint16Array(259);
const LEN_TO_EXBITS = new Uint8Array(259);
const LEN_TO_EXVAL = new Uint8Array(259);
for (let s = 0; s < 29; s++) {
  const base = LEN_BASE[s];
  const eb = LEN_EXTRA[s];
  const end = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = base; l <= end; l++) {
    LEN_TO_SYM[l] = 257 + s;
    LEN_TO_EXBITS[l] = eb;
    LEN_TO_EXVAL[l] = l - base;
  }
}

const DIST_SYM_LO = new Uint8Array(257);
const DIST_SYM_HI = new Uint8Array(256);
for (let s = 0; s < 30; s++) {
  const base = DIST_BASE[s];
  const end = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  if (end <= 256) {
    for (let d = base; d <= end; d++) DIST_SYM_LO[d] = s;
  } else {
    const lo = (base - 1) >>> 7;
    const hi = (end - 1) >>> 7;
    for (let k = lo; k <= hi; k++) DIST_SYM_HI[k] = s;
  }
}

function distSym(d) {
  return d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
}

const FIXED_LL_LENS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LL_LENS[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LL_LENS[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LL_LENS[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LL_LENS[i] = 8;
const FIXED_D_LENS = new Uint8Array(30).fill(5);

const SPARSE_LENS = new Int32Array([
  18, 22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257,
]);

// ---------------------------------------------------------------- Exact Package-Merge Huffman

const PM_MAX_SYM = 288;
const PM_MAX_BITS = 16;
const PM_MAX_ITEMS = PM_MAX_SYM * 2;
const pmLeafSym = new Int32Array(PM_MAX_SYM);
const pmLeafW = new Float64Array(PM_MAX_SYM);
const pmCurW = new Float64Array(PM_MAX_ITEMS);
const pmNextW = new Float64Array(PM_MAX_ITEMS);
const pmPkgW = new Float64Array(PM_MAX_SYM);
const pmNodeType = new Int32Array(PM_MAX_BITS * PM_MAX_ITEMS);

export function buildLengthLimitedLengths(freqs, nSyms, maxBits, outLens) {
  outLens.fill(0, 0, nSyms);
  let count = 0;
  for (let i = 0; i < nSyms; i++) {
    if (freqs[i] > 0) {
      pmLeafSym[count] = i;
      pmLeafW[count] = freqs[i];
      count++;
    }
  }
  if (count === 0) return 0;
  if (count === 1) {
    outLens[pmLeafSym[0]] = 1;
    return 1;
  }

  for (let i = 1; i < count; i++) {
    const w = pmLeafW[i];
    const s = pmLeafSym[i];
    let j = i - 1;
    while (j >= 0 && (pmLeafW[j] > w || (pmLeafW[j] === w && pmLeafSym[j] > s))) {
      pmLeafW[j + 1] = pmLeafW[j];
      pmLeafSym[j + 1] = pmLeafSym[j];
      j--;
    }
    pmLeafW[j + 1] = w;
    pmLeafSym[j + 1] = s;
  }

  for (let i = 0; i < count; i++) {
    pmCurW[i] = pmLeafW[i];
    pmNodeType[i] = i;
  }
  let curLen = count;

  for (let lv = 1; lv < maxBits; lv++) {
    const nPkg = curLen >>> 1;
    for (let p = 0; p < nPkg; p++) {
      pmPkgW[p] = pmCurW[p * 2] + pmCurW[p * 2 + 1];
    }
    const base = lv * PM_MAX_ITEMS;
    let li = 0, pi = 0, oi = 0;
    while (li < count && pi < nPkg) {
      if (pmLeafW[li] <= pmPkgW[pi]) {
        pmNextW[oi] = pmLeafW[li];
        pmNodeType[base + oi] = li;
        li++;
      } else {
        pmNextW[oi] = pmPkgW[pi];
        pmNodeType[base + oi] = -(pi + 1);
        pi++;
      }
      oi++;
    }
    while (li < count) {
      pmNextW[oi] = pmLeafW[li];
      pmNodeType[base + oi] = li;
      li++;
      oi++;
    }
    while (pi < nPkg) {
      pmNextW[oi] = pmPkgW[pi];
      pmNodeType[base + oi] = -(pi + 1);
      pi++;
      oi++;
    }
    curLen = oi;
    for (let i = 0; i < curLen; i++) pmCurW[i] = pmNextW[i];
  }

  let take = 2 * count - 2;
  for (let lv = maxBits - 1; lv >= 0; lv--) {
    const base = lv * PM_MAX_ITEMS;
    let nextTake = 0;
    for (let i = 0; i < take; i++) {
      const t = pmNodeType[base + i];
      if (t >= 0) outLens[pmLeafSym[t]]++;
      else nextTake += 2;
    }
    take = nextTake;
  }
  return count;
}

function buildCanonicalCodes(lens, nSyms, outCodes) {
  const blCount = new Int32Array(16);
  for (let i = 0; i < nSyms; i++) {
    const l = lens[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits <= 15; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let i = 0; i < nSyms; i++) {
    const l = lens[i];
    if (l > 0) {
      let c = nextCode[l]++;
      let r = 0;
      for (let b = 0; b < l; b++) {
        r = (r << 1) | (c & 1);
        c >>>= 1;
      }
      outCodes[i] = r;
    } else {
      outCodes[i] = 0;
    }
  }
}

// ---------------------------------------------------------------- Fast 1-Pass Greedy Header & Entropy Proxy

const clFreqFast = new Int32Array(19);
const clLensFast = new Uint8Array(19);
const rleSeq = new Uint8Array(320);

function estimateHeaderBitsFast(llLens, hlit, dLens, hdist) {
  const total = hlit + hdist;
  for (let i = 0; i < hlit; i++) rleSeq[i] = llLens[i];
  for (let i = 0; i < hdist; i++) rleSeq[hlit + i] = dLens[i];

  clFreqFast.fill(0);
  let extraBits = 0;
  let i = 0;
  while (i < total) {
    const v = rleSeq[i];
    let run = 1;
    while (i + run < total && rleSeq[i + run] === v) run++;
    if (v === 0) {
      let rem = run;
      while (rem >= 11) {
        const k = rem > 138 ? 138 : rem;
        clFreqFast[18]++;
        extraBits += 7;
        rem -= k;
      }
      if (rem >= 3) {
        clFreqFast[17]++;
        extraBits += 3;
      } else {
        clFreqFast[0] += rem;
      }
    } else {
      clFreqFast[v]++;
      let rem = run - 1;
      while (rem >= 3) {
        const k = rem > 6 ? 6 : rem;
        clFreqFast[16]++;
        extraBits += 2;
        rem -= k;
      }
      clFreqFast[v] += rem;
    }
    i += run;
  }

  buildLengthLimitedLengths(clFreqFast, 19, 7, clLensFast);
  let hclen = 4;
  for (let k = 18; k >= 4; k--) {
    if (clLensFast[CL_ORDER[k]] > 0) { hclen = k + 1; break; }
  }
  let bits = 17 + 3 * hclen + extraBits;
  for (let c = 0; c < 19; c++) bits += clFreqFast[c] * clLensFast[c];
  return bits;
}

function estimateSplitSearchBits(llFreq, dFreq, extraBits, rawBytes) {
  let sumLl = 0, usedLl = 0;
  for (let i = 0; i < 286; i++) {
    const f = llFreq[i];
    if (f > 0) { sumLl += f; usedLl++; }
  }
  let sumD = 0, usedD = 0;
  for (let i = 0; i < 30; i++) {
    const f = dFreq[i];
    if (f > 0) { sumD += f; usedD++; }
  }

  let dynBits = extraBits + 64 + (usedLl + usedD) * 3.1;
  if (sumLl > 0) {
    const logLl = Math.log2(sumLl);
    for (let i = 0; i < 286; i++) {
      const f = llFreq[i];
      if (f > 0) {
        let len = logLl - Math.log2(f);
        if (len < 1.0) len = 1.0;
        else if (len > 15.0) len = 15.0;
        dynBits += f * len;
      }
    }
  }
  if (sumD > 0) {
    const logD = Math.log2(sumD);
    for (let i = 0; i < 30; i++) {
      const f = dFreq[i];
      if (f > 0) {
        let len = logD - Math.log2(f);
        if (len < 1.0) len = 1.0;
        else if (len > 15.0) len = 15.0;
        dynBits += f * len;
      }
    }
  }

  let fixBits = 3 + extraBits;
  for (let i = 0; i < 286; i++) fixBits += llFreq[i] * FIXED_LL_LENS[i];
  for (let i = 0; i < 30; i++) fixBits += dFreq[i] * 5;

  const stoBits = Math.max(1, Math.ceil(rawBytes / 65535)) * 40 + rawBytes * 8 + 7;
  return dynBits <= fixBits ? (dynBits <= stoBits ? dynBits : stoBits) : (fixBits <= stoBits ? fixBits : stoBits);
}

// ---------------------------------------------------------------- Exact RLE DP for Dynamic Header

const rleDp = new Float64Array(321);
const rleOp = new Uint8Array(320);
const rleStep = new Uint8Array(320);
const clFreq = new Int32Array(19);
const clLens = new Uint8Array(19);
const clCost = new Float64Array(19);
const rleTokSym = new Uint8Array(320);
const rleTokEx = new Uint8Array(320);

function encodeRleDp(llLens, hlit, dLens, hdist, emitTokens, maxIters = 3) {
  const total = hlit + hdist;
  for (let i = 0; i < hlit; i++) rleSeq[i] = llLens[i];
  for (let i = 0; i < hdist; i++) rleSeq[hlit + i] = dLens[i];

  for (let i = 0; i < 19; i++) clCost[i] = 4.0;
  clCost[0] = 3.0;
  clCost[16] = 3.5;
  clCost[17] = 3.5;
  clCost[18] = 3.5;

  let bestBits = 1e18;
  let bestHclen = 4;
  let bestTokLen = 0;
  const bestClLens = emitTokens ? new Uint8Array(19) : null;
  const bestTokSym = emitTokens ? new Uint8Array(320) : null;
  const bestTokEx = emitTokens ? new Uint8Array(320) : null;

  for (let iter = 0; iter < maxIters; iter++) {
    rleDp[total] = 0;
    for (let i = total - 1; i >= 0; i--) {
      const v = rleSeq[i];
      let best = clCost[v] + rleDp[i + 1];
      let op = 0;
      let st = 1;

      if (i > 0 && v === rleSeq[i - 1]) {
        const lim = i + 6 < total ? 6 : total - i;
        let run = 1;
        while (run < lim && rleSeq[i + run] === v) run++;
        if (run >= 3) {
          const c16 = clCost[16] + 2;
          for (let k = 3; k <= run; k++) {
            const cand = c16 + rleDp[i + k];
            if (cand < best) { best = cand; op = 16; st = k; }
          }
        }
      }

      if (v === 0) {
        const lim = i + 138 < total ? 138 : total - i;
        let run = 1;
        while (run < lim && rleSeq[i + run] === 0) run++;
        if (run >= 3) {
          const kMax17 = run < 10 ? run : 10;
          const c17 = clCost[17] + 3;
          for (let k = 3; k <= kMax17; k++) {
            const cand = c17 + rleDp[i + k];
            if (cand < best) { best = cand; op = 17; st = k; }
          }
        }
        if (run >= 11) {
          const c18 = clCost[18] + 7;
          for (let k = 11; k <= run; k++) {
            const cand = c18 + rleDp[i + k];
            if (cand < best) { best = cand; op = 18; st = k; }
          }
        }
      }

      rleDp[i] = best;
      rleOp[i] = op;
      rleStep[i] = st;
    }

    clFreq.fill(0);
    let tokLen = 0;
    let extraBits = 0;
    for (let i = 0; i < total; ) {
      const op = rleOp[i];
      const st = rleStep[i];
      if (op === 0) {
        const sym = rleSeq[i];
        clFreq[sym]++;
        if (emitTokens) { rleTokSym[tokLen] = sym; rleTokEx[tokLen] = 0; }
        tokLen++;
      } else if (op === 16) {
        clFreq[16]++;
        extraBits += 2;
        if (emitTokens) { rleTokSym[tokLen] = 16; rleTokEx[tokLen] = st - 3; }
        tokLen++;
      } else if (op === 17) {
        clFreq[17]++;
        extraBits += 3;
        if (emitTokens) { rleTokSym[tokLen] = 17; rleTokEx[tokLen] = st - 3; }
        tokLen++;
      } else {
        clFreq[18]++;
        extraBits += 7;
        if (emitTokens) { rleTokSym[tokLen] = 18; rleTokEx[tokLen] = st - 11; }
        tokLen++;
      }
      i += st;
    }

    buildLengthLimitedLengths(clFreq, 19, 7, clLens);
    let hclen = 4;
    for (let k = 18; k >= 4; k--) {
      if (clLens[CL_ORDER[k]] > 0) { hclen = k + 1; break; }
    }
    let headerBits = 3 + 5 + 5 + 4 + 3 * hclen + extraBits;
    for (let c = 0; c < 19; c++) headerBits += clFreq[c] * clLens[c];

    if (headerBits < bestBits) {
      bestBits = headerBits;
      bestHclen = hclen;
      bestTokLen = tokLen;
      if (emitTokens) {
        bestClLens.set(clLens);
        bestTokSym.set(rleTokSym.subarray(0, tokLen));
        bestTokEx.set(rleTokEx.subarray(0, tokLen));
      }
    }

    let maxL = 1;
    for (let c = 0; c < 19; c++) if (clLens[c] > maxL) maxL = clLens[c];
    for (let c = 0; c < 19; c++) {
      clCost[c] = clLens[c] > 0 ? clLens[c] : (maxL + 2.5);
    }
    if (iter === 2 && maxIters >= 4) {
      for (const rSym of [16, 17, 18]) {
        if (clFreq[rSym] === 1) clCost[rSym] = 30.0;
      }
    }
  }

  if (!emitTokens) return bestBits;
  return {
    bits: bestBits,
    hclen: bestHclen,
    clLens: bestClLens,
    tokLen: bestTokLen,
    tokSym: bestTokSym,
    tokEx: bestTokEx,
  };
}

function optimizeCountsForRle(counts, length, outCounts, diffLimit = 4) {
  for (let i = 0; i < length; i++) outCounts[i] = counts[i];
  let len = length;
  while (len > 0 && outCounts[len - 1] === 0) len--;
  if (len === 0) return;

  const good = new Uint8Array(len);
  let sym = outCounts[0];
  let stride = 0;
  for (let i = 0; i <= len; i++) {
    if (i === len || outCounts[i] !== sym) {
      if ((sym === 0 && stride >= 5) || (sym !== 0 && stride >= 7)) {
        for (let k = i - stride; k < i; k++) good[k] = 1;
      }
      stride = 1;
      if (i < len) sym = outCounts[i];
    } else {
      stride++;
    }
  }

  stride = 0;
  let limit = outCounts[0];
  let sum = 0;
  for (let i = 0; i <= len; i++) {
    if (i === len || good[i] || (i > 0 && good[i - 1]) || Math.abs(outCounts[i] - limit) >= diffLimit) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let count = Math.floor((sum + (stride >>> 1)) / stride);
        if (count < 1) count = 1;
        if (sum === 0) count = 0;
        for (let k = i - stride; k < i; k++) outCounts[k] = count;
      }
      stride = 0;
      sum = 0;
      if (i < len - 3) {
        limit = Math.floor((outCounts[i] + outCounts[i + 1] + outCounts[i + 2] + outCounts[i + 3] + 2) / 4);
      } else if (i < len) {
        limit = outCounts[i];
      } else {
        limit = 0;
      }
    }
    stride++;
    if (i < len) sum += outCounts[i];
  }
}

function deflOptSwapLengths(llLens, hlit, dLens, hdist, llFreq, dFreq, extraBits) {
  let payload = extraBits;
  for (let i = 0; i < hlit; i++) payload += llFreq[i] * llLens[i];
  for (let i = 0; i < hdist; i++) payload += dFreq[i] * dLens[i];
  let bestTotal = payload + encodeRleDp(llLens, hlit, dLens, hdist, false, 4);

  const active = [];
  for (let i = 0; i < hlit; i++) if (llLens[i] > 0) active.push(i);
  if (active.length < 3) return bestTotal;

  for (let pass = 0; pass < 2; pass++) {
    let improved = false;
    for (let idx = 0; idx < active.length; idx++) {
      const a = active[idx];
      const la = llLens[a];
      let targetL = 0;
      if (a > 0 && a + 1 < hlit && llLens[a - 1] === llLens[a + 1] && llLens[a - 1] > 0 && llLens[a - 1] !== la) {
        targetL = llLens[a - 1];
      } else if (a >= 2 && llLens[a - 1] === llLens[a - 2] && llLens[a - 1] > 0 && llLens[a - 1] !== la) {
        targetL = llLens[a - 1];
      } else if (a + 2 < hlit && llLens[a + 1] === llLens[a + 2] && llLens[a + 1] > 0 && llLens[a + 1] !== la) {
        targetL = llLens[a + 1];
      }
      if (targetL === 0) continue;

      let bestB = -1;
      let bestDeltaPay = 12;
      for (let j = 0; j < active.length; j++) {
        const b = active[j];
        if (b === a || llLens[b] !== targetL) continue;
        const dPay = (llFreq[a] * targetL + llFreq[b] * la) - (llFreq[a] * la + llFreq[b] * targetL);
        if (dPay < bestDeltaPay) {
          bestDeltaPay = dPay;
          bestB = b;
        }
      }
      if (bestB < 0) continue;

      llLens[a] = targetL;
      llLens[bestB] = la;
      const newPay = payload + bestDeltaPay;
      const newTot = newPay + encodeRleDp(llLens, hlit, dLens, hdist, false, 4);
      if (newTot < bestTotal) {
        bestTotal = newTot;
        payload = newPay;
        improved = true;
      } else {
        llLens[a] = la;
        llLens[bestB] = targetL;
      }
    }
    if (!improved) break;
  }
  // Also try Kraft-valid swaps on the distance code-length table (dLens[0..hdist-1]).
  if (hdist >= 4) {
    for (let a = 0; a < hdist; a++) {
      const la = dLens[a];
      if (la === 0) continue;
      let targetL = 0;
      if (a > 0 && a + 1 < hdist && dLens[a - 1] === dLens[a + 1] && dLens[a - 1] > 0 && dLens[a - 1] !== la) {
        targetL = dLens[a - 1];
      } else if (a >= 2 && dLens[a - 1] === dLens[a - 2] && dLens[a - 1] > 0 && dLens[a - 1] !== la) {
        targetL = dLens[a - 1];
      } else if (a + 2 < hdist && dLens[a + 1] === dLens[a + 2] && dLens[a + 1] > 0 && dLens[a + 1] !== la) {
        targetL = dLens[a + 1];
      }
      if (targetL === 0) continue;
      let bestB = -1;
      let bestDeltaPay = 10;
      for (let b = 0; b < hdist; b++) {
        if (b === a || dLens[b] !== targetL) continue;
        const dPay = (dFreq[a] * targetL + dFreq[b] * la) - (dFreq[a] * la + dFreq[b] * targetL);
        if (dPay < bestDeltaPay) { bestDeltaPay = dPay; bestB = b; }
      }
      if (bestB < 0) continue;
      dLens[a] = targetL;
      dLens[bestB] = la;
      const newPay = payload + bestDeltaPay;
      const newTot = newPay + encodeRleDp(llLens, hlit, dLens, hdist, false, 4);
      if (newTot < bestTotal) {
        bestTotal = newTot;
        payload = newPay;
      } else {
        dLens[a] = la;
        dLens[bestB] = targetL;
      }
    }
  }
  return bestTotal;
}

const tmpLlLens = new Uint8Array(286);
const tmpDLens = new Uint8Array(30);
const tmpLlSmooth = new Int32Array(286);
const tmpDSmooth = new Int32Array(30);
const tmpLlAlt = new Int32Array(286);

function evalDynamicTree(llFreq, dFreq, extraBits, fastOnly) {
  let bestBits = 1e18;
  let bestMode = 0;

  const testPair = (lf, df, trueLf, trueDf, exB, mode, fastHdr) => {
    buildLengthLimitedLengths(lf, 286, 15, tmpLlLens);
    buildLengthLimitedLengths(df, 30, 15, tmpDLens);
    let hlit = 257;
    for (let i = 285; i >= 257; i--) { if (tmpLlLens[i] > 0) { hlit = i + 1; break; } }
    let hdist = 1;
    for (let i = 29; i >= 1; i--) { if (tmpDLens[i] > 0) { hdist = i + 1; break; } }

    let payload = exB;
    for (let i = 0; i < 286; i++) payload += trueLf[i] * tmpLlLens[i];
    for (let i = 0; i < 30; i++) payload += trueDf[i] * tmpDLens[i];
    if (payload >= bestBits) return;

    const hdr = fastHdr
      ? estimateHeaderBitsFast(tmpLlLens, hlit, tmpDLens, hdist)
      : encodeRleDp(tmpLlLens, hlit, tmpDLens, hdist, false, 4);
    const total = hdr + payload;
    if (total < bestBits) {
      bestBits = total;
      bestMode = mode;
    }
  };

  testPair(llFreq, dFreq, llFreq, dFreq, extraBits, 0, fastOnly);
  if (!fastOnly) {
    optimizeCountsForRle(llFreq, 286, tmpLlSmooth, 4);
    optimizeCountsForRle(dFreq, 30, tmpDSmooth, 4);
    testPair(tmpLlSmooth, tmpDSmooth, llFreq, dFreq, extraBits, 1, false);

    optimizeCountsForRle(llFreq, 286, tmpLlSmooth, 8);
    optimizeCountsForRle(dFreq, 30, tmpDSmooth, 8);
    testPair(tmpLlSmooth, tmpDSmooth, llFreq, dFreq, extraBits, 4, false);

    if (llFreq[285] > 0 && llFreq[285] <= 24) {
      tmpLlAlt.set(llFreq);
      tmpLlAlt[284] += llFreq[285];
      const addedEx = llFreq[285] * 5;
      tmpLlAlt[285] = 0;
      testPair(tmpLlAlt, dFreq, tmpLlAlt, dFreq, extraBits + addedEx, 2, false);
      optimizeCountsForRle(tmpLlAlt, 286, tmpLlSmooth, 4);
      optimizeCountsForRle(dFreq, 30, tmpDSmooth, 4);
      testPair(tmpLlSmooth, tmpDSmooth, tmpLlAlt, dFreq, extraBits + addedEx, 3, false);
    }
  }
  return { bits: bestBits, mode: bestMode };
}

function evalFixedBits(llFreq, dFreq, extraBits) {
  let bits = 3 + extraBits;
  for (let i = 0; i < 286; i++) bits += llFreq[i] * FIXED_LL_LENS[i];
  for (let i = 0; i < 30; i++) bits += dFreq[i] * 5;
  return bits;
}

function evalStoredBits(rawBytes) {
  const blocks = Math.max(1, Math.ceil(rawBytes / 65535));
  return blocks * 40 + rawBytes * 8 + 7;
}

function evalAutoBlockBits(llFreq, dFreq, extraBits, rawBytes, fastOnly = true) {
  const dyn = evalDynamicTree(llFreq, dFreq, extraBits, fastOnly).bits;
  const fix = evalFixedBits(llFreq, dFreq, extraBits);
  const sto = evalStoredBits(rawBytes);
  return dyn <= fix ? (dyn <= sto ? dyn : sto) : (fix <= sto ? fix : sto);
}

// ---------------------------------------------------------------- Bit Writer

class BitWriter {
  constructor(initialCap = 65536) {
    this.buf = new Uint8Array(initialCap);
    this.pos = 0;
    this.bitBuf = 0;
    this.bitCount = 0;
  }
  ensure(extra) {
    if (this.pos + extra > this.buf.length) {
      let next = this.buf.length * 2;
      while (next < this.pos + extra) next *= 2;
      const nb = new Uint8Array(next);
      nb.set(this.buf.subarray(0, this.pos));
      this.buf = nb;
    }
  }
  writeBits(val, n) {
    this.bitBuf |= val << this.bitCount;
    this.bitCount += n;
    while (this.bitCount >= 8) {
      if (this.pos >= this.buf.length) this.ensure(4096);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount -= 8;
    }
  }
  alignByte() {
    if (this.bitCount > 0) {
      if (this.pos >= this.buf.length) this.ensure(16);
      this.buf[this.pos++] = this.bitBuf & 0xff;
      this.bitBuf = 0;
      this.bitCount = 0;
    }
  }
  writeRawBytes(src, start, len) {
    this.ensure(len + 16);
    this.buf.set(src.subarray(start, start + len), this.pos);
    this.pos += len;
  }
  finish() {
    this.alignByte();
    return this.buf.subarray(0, this.pos);
  }
}

// ---------------------------------------------------------------- Run-Length & Vertical-Match Precomputation

function computeSame1(data) {
  const n = data.length;
  const same = new Uint16Array(n);
  if (n === 0) return same;
  same[n - 1] = 1;
  for (let i = n - 2; i >= 0; i--) {
    if (data[i] === data[i + 1]) {
      const s = same[i + 1] + 1;
      same[i] = s < 65535 ? s : 65535;
    } else {
      same[i] = 1;
    }
  }
  return same;
}

function computeSameP(data, bpp) {
  if (bpp <= 1) return null;
  const n = data.length;
  const sameP = new Uint16Array(n);
  for (let i = n - bpp - 1; i >= 0; i--) {
    if (data[i] === data[i + bpp]) {
      const s = sameP[i + 1] + 1;
      sameP[i] = s < 65535 ? s : 65535;
    }
  }
  return sameP;
}

// Uncapped up to 65535 so we know exact length of multi-row identical bands!
function computeSameRow(data, rowLen) {
  if (rowLen <= 0 || rowLen > 32768) return null;
  const n = data.length;
  const sameRow = new Uint16Array(n);
  for (let i = n - 1; i >= rowLen; i--) {
    if (data[i] === data[i - rowLen]) {
      const s = (i + 1 < n ? sameRow[i + 1] : 0) + 1;
      sameRow[i] = s < 65535 ? s : 65535;
    }
  }
  return sameRow;
}

// ---------------------------------------------------------------- Zero-Sublen Direct Pareto Match Finder

const HSIZE = 65536;
const HMASK = 65535;
const H2SIZE = 32768;
const H2MASK = 32767;
const WSIZE = 32768;
const WMASK = 32767;

const mfHead = new Int32Array(HSIZE);
const mfPrev = new Int32Array(WSIZE);
const mfHead2 = new Int32Array(H2SIZE);
const mfPrev2 = new Int32Array(WSIZE);

const parL = new Uint16Array(260);
const parD = new Uint16Array(260);

function insertPareto(cnt, l, d) {
  if (cnt === 0) {
    parL[0] = l;
    parD[0] = d;
    return 1;
  }
  if (d >= parD[cnt - 1]) {
    if (l <= parL[cnt - 1]) return cnt;
    if (d === parD[cnt - 1]) {
      parL[cnt - 1] = l;
      return cnt;
    }
    parL[cnt] = l;
    parD[cnt] = d;
    return cnt + 1;
  }
  let k = 0;
  while (k < cnt && parD[k] < d) k++;
  if (k > 0 && parL[k - 1] >= l) return cnt;
  let j = k;
  while (j < cnt && parL[j] <= l) j++;
  const tail = cnt - j;
  if (j === k) {
    for (let t = cnt - 1; t >= k; t--) {
      parL[t + 1] = parL[t];
      parD[t + 1] = parD[t];
    }
  } else if (j > k + 1) {
    for (let t = 0; t < tail; t++) {
      parL[k + 1 + t] = parL[j + t];
      parD[k + 1 + t] = parD[j + t];
    }
  }
  parL[k] = l;
  parD[k] = d;
  return k + 1 + tail;
}

function buildBlockMatches(data, same1, sameP, sameRow, blockStart, blockEnd, bpp, rowLen, maxChain) {
  const B = blockEnd - blockStart;
  const mOff = new Int32Array(B + 1);
  let cap = Math.max(4096, B * 2);
  let mLen = new Uint16Array(cap);
  let mDist = new Uint16Array(cap);
  let mTop = 0;

  mfHead.fill(-1);
  mfPrev.fill(-1);
  mfHead2.fill(-1);
  mfPrev2.fill(-1);

  const winStart = Math.max(0, blockStart - WSIZE);
  const dataLen = data.length;

  const insertPos = (p) => {
    if (p + 2 >= dataLen) return;
    const s1 = same1[p];
    if (s1 >= 3 && s1 <= 258) {
      const h2 = ((data[p] << 7) ^ s1) & H2MASK;
      mfPrev2[p & WMASK] = mfHead2[h2];
      mfHead2[h2] = p;
    }
    if (s1 >= 4 && p > winStart && data[p - 1] === data[p]) return;
    if (sameP !== null && p >= bpp + winStart && sameP[p - bpp] > 260 && sameP[p] > 260) return;

    const h = (((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) + (data[p] << 1) + (data[p + 2] << 8)) & HMASK;
    mfPrev[p & WMASK] = mfHead[h];
    mfHead[h] = p;
  };

  for (let p = winStart; p < blockStart; p++) insertPos(p);

  const ensureMatchCap = (need) => {
    if (mTop + need > cap) {
      while (mTop + need > cap) cap *= 2;
      const nl = new Uint16Array(cap); nl.set(mLen.subarray(0, mTop)); mLen = nl;
      const nd = new Uint16Array(cap); nd.set(mDist.subarray(0, mTop)); mDist = nd;
    }
  };

  for (let i = 0; i < B; i++) {
    mOff[i] = mTop;
    const pos = blockStart + i;
    const rem = blockEnd - pos;
    if (rem < 3) {
      insertPos(pos);
      continue;
    }
    const maxL = rem < 258 ? rem : 258;
    const s1 = same1[pos];
    const b0 = data[pos];
    const minP = pos > WSIZE ? pos - WSIZE : 0;

    // FAST PATH 1: Inside period-1 run (dist=1 matches r1 bytes, exact run-crossing via mfHead2).
    if (s1 >= 3 && pos > minP && data[pos - 1] === b0) {
      // Skip interior of >520-byte run core (DP jumps directly across K*258 bytes, and insertPos is a no-op while s1 > 258!).
      if (i > 0 && s1 >= 520 && rem >= 520) {
        const span = s1 < rem ? s1 : rem;
        const K = ((span - 260) / 258) | 0;
        if (K >= 1) {
          const jumpSpan = K * 258;
          mOff.fill(mTop, i, i + jumpSpan);
          i += jumpSpan - 1;
          continue;
        }
      }
      const r1 = s1 < maxL ? s1 : maxL;
      if (r1 === maxL) {
        ensureMatchCap(1);
        mLen[mTop] = maxL; mDist[mTop] = 1; mTop++;
        // No insertPos needed when s1 >= 259 (s1 > 258 skips head2, s1 >= 4 skips head1!).
        if (s1 <= 258) insertPos(pos);
        continue;
      }
      parL[0] = r1;
      parD[0] = 1;
      let pCnt = 1;
      let bestL = r1;

      const h2 = ((b0 << 7) ^ r1) & H2MASK;
      let cur2 = mfHead2[h2];
      let c2 = r1 <= 6 ? 96 : 48;
      const nextByte = data[pos + r1];
      while (cur2 >= minP && c2-- > 0) {
        if (same1[cur2] === r1 && data[cur2] === b0 && data[cur2 + r1] === nextByte) {
          let l = r1 + 1;
          while (l < maxL && data[cur2 + l] === data[pos + l]) l++;
          if (l > bestL) {
            parL[pCnt] = l;
            parD[pCnt] = pos - cur2;
            pCnt++;
            bestL = l;
            if (bestL === maxL) break;
          }
        }
        const nxt = mfPrev2[cur2 & WMASK];
        if (nxt >= cur2) break;
        cur2 = nxt;
      }

      if (bestL < maxL && sameRow !== null) {
        const sr = sameRow[pos] < maxL ? sameRow[pos] : maxL;
        if (sr > bestL) {
          pCnt = insertPareto(pCnt, sr, rowLen);
          bestL = sr;
        }
      }

      ensureMatchCap(pCnt);
      for (let k = 0; k < pCnt; k++) { mLen[mTop] = parL[k]; mDist[mTop] = parD[k]; mTop++; }
      insertPos(pos);
      continue;
    }

    // FAST PATH 2: Inside long period-bpp solid color span (dist=bpp achieves maxL=258).
    if (sameP !== null && pos >= bpp + minP && sameP[pos - bpp] >= maxL) {
      const spPrev = sameP[pos - bpp];
      if (i >= bpp && spPrev >= 528 && rem >= 528) {
        const span = spPrev < rem ? spPrev : rem;
        const K = ((span - 268) / 258) | 0;
        if (K >= 1) {
          const jumpSpan = K * 258;
          mOff.fill(mTop, i, i + jumpSpan);
          i += jumpSpan - 1;
          continue;
        }
      }
      ensureMatchCap(1);
      mLen[mTop] = maxL; mDist[mTop] = bpp; mTop++;
      if (sameP[pos] <= 260) insertPos(pos);
      continue;
    }

    // FAST PATH 3: Identical scanline span (sameRow[pos] >= maxL = 258 in O(1)!).
    const srRaw = sameRow !== null ? sameRow[pos] : 0;
    const sr = srRaw < maxL ? srRaw : maxL;
    if (sr === maxL && pos - rowLen >= minP) {
      let pCnt = 0;
      let bestL = 2;
      if (sameP !== null && pos >= bpp + minP) {
        const sp = sameP[pos - bpp];
        if (sp >= 3) {
          bestL = sp < maxL ? sp : maxL;
          parL[0] = bestL;
          parD[0] = bpp;
          pCnt = 1;
        }
      }
      if (bestL < maxL) {
        const b1 = data[pos + 1], b2 = data[pos + 2];
        const h = (((b0 << 10) ^ (b1 << 5) ^ b2) + (b0 << 1) + (b2 << 8)) & HMASK;
        let cur = mfHead[h];
        const closeMin = Math.max(minP, pos - rowLen + 1);
        let cClose = 4;
        let endByte = data[pos + bestL];
        while (cur >= closeMin && cClose-- > 0) {
          if (data[cur + bestL] === endByte && data[cur] === b0 && data[cur + 1] === b1 && data[cur + 2] === b2) {
            let l = 3;
            while (l < maxL && data[cur + l] === data[pos + l]) l++;
            if (l > bestL) {
              parL[pCnt] = l;
              parD[pCnt] = pos - cur;
              pCnt++;
              bestL = l;
              if (bestL === maxL) break;
              endByte = data[pos + bestL];
            }
          }
          const nxt = mfPrev[cur & WMASK];
          if (nxt >= cur) break;
          cur = nxt;
        }
        if (bestL < maxL) {
          parL[pCnt] = maxL;
          parD[pCnt] = rowLen;
          pCnt++;
        }
      }
      ensureMatchCap(pCnt);
      for (let k = 0; k < pCnt; k++) { mLen[mTop] = parL[k]; mDist[mTop] = parD[k]; mTop++; }
      insertPos(pos);
      continue;
    }

    // GENERAL PATH: Direct Pareto list.
    const b1 = data[pos + 1];
    const b2 = data[pos + 2];
    let pCnt = 0;
    let bestL = 2;

    if (sameP !== null && pos >= bpp + minP) {
      const sp = sameP[pos - bpp];
      if (sp >= 3) {
        bestL = sp < maxL ? sp : maxL;
        parL[0] = bestL;
        parD[0] = bpp;
        pCnt = 1;
      }
    }

    const h = (((b0 << 10) ^ (b1 << 5) ^ b2) + (b0 << 1) + (b2 << 8)) & HMASK;
    let cur = mfHead[h];
    let chain = maxChain;
    if (bestL >= 32 && chain > 32) chain = 32;
    else if (bestL >= 12 && chain > 64) chain = 64;
    let endByte = data[pos + bestL];
    let endByteM1 = data[pos + bestL - 1];

    while (cur >= minP && chain-- > 0) {
      if (data[cur + bestL] === endByte && data[cur + bestL - 1] === endByteM1 && data[cur] === b0 && data[cur + 1] === b1 && data[cur + 2] === b2) {
        let l = 3;
        if (s1 >= 3 && same1[cur] >= 3) {
          const r = s1 < same1[cur] ? s1 : same1[cur];
          l = r < maxL ? r : maxL;
        }
        while (l < maxL && data[cur + l] === data[pos + l]) l++;
        if (l > bestL) {
          const d = pos - cur;
          if (pCnt > 0 && d <= parD[pCnt - 1]) {
            pCnt = insertPareto(pCnt, l, d);
          } else {
            parL[pCnt] = l;
            parD[pCnt] = d;
            pCnt++;
          }
          bestL = l;
          if (bestL === maxL) break;
          endByte = data[pos + bestL];
          endByteM1 = data[pos + bestL - 1];
          if (bestL >= 32 && chain > 32) chain = 32;
          else if (bestL >= 12 && chain > 64) chain = 64;
        }
      }
      const nxt = mfPrev[cur & WMASK];
      if (nxt >= cur) break;
      cur = nxt;
    }

    if (sr >= 3 && pos - rowLen >= minP) {
      pCnt = insertPareto(pCnt, sr, rowLen);
      if (sr > bestL) bestL = sr;
    }

    if (bestL < maxL && rowLen * 2 <= WSIZE && pos - rowLen * 2 >= minP) {
      const d2 = rowLen * 2;
      const cp = pos - d2;
      if (data[cp + bestL] === data[pos + bestL] && data[cp] === b0 && data[cp + 1] === b1 && data[cp + 2] === b2) {
        let l = 3;
        while (l < maxL && data[cp + l] === data[pos + l]) l++;
        if (l >= 3) {
          pCnt = insertPareto(pCnt, l, d2);
          if (l > bestL) bestL = l;
        }
      }
    }

    if (s1 >= 4 && s1 < maxL && bestL < maxL) {
      const h2 = ((b0 << 7) ^ s1) & H2MASK;
      let cur2 = mfHead2[h2];
      let c2 = 64;
      const nextByte = data[pos + s1];
      while (cur2 >= minP && c2-- > 0) {
        if (same1[cur2] === s1 && data[cur2] === b0 && data[cur2 + s1] === nextByte) {
          let l = s1 + 1;
          while (l < maxL && data[cur2 + l] === data[pos + l]) l++;
          pCnt = insertPareto(pCnt, l, pos - cur2);
          if (l > bestL) bestL = l;
          if (bestL === maxL) break;
        }
        const nxt = mfPrev2[cur2 & WMASK];
        if (nxt >= cur2) break;
        cur2 = nxt;
      }
    }

    if (pCnt > 0) {
      ensureMatchCap(pCnt);
      for (let k = 0; k < pCnt; k++) { mLen[mTop] = parL[k]; mDist[mTop] = parD[k]; mTop++; }
    }

    insertPos(pos);
  }
  mOff[B] = mTop;
  return { mOff, mLen, mDist, mTop };
}

// ---------------------------------------------------------------- Fast Lazy LZ77

function fastLazyLz77(data, same1, sameP, sameRow, bpp, rowLen) {
  const n = data.length;
  mfHead.fill(-1);
  mfPrev.fill(-1);

  let cap = Math.max(1024, (n >>> 2) + 1024);
  let tokLitLen = new Uint16Array(cap);
  let tokDist = new Uint16Array(cap);
  let tokPos = new Int32Array(cap);
  let tLen = 0;

  const pushTok = (ll, d, p) => {
    if (tLen >= cap) {
      cap *= 2;
      const a = new Uint16Array(cap); a.set(tokLitLen); tokLitLen = a;
      const b = new Uint16Array(cap); b.set(tokDist); tokDist = b;
      const c = new Int32Array(cap); c.set(tokPos); tokPos = c;
    }
    tokLitLen[tLen] = ll;
    tokDist[tLen] = d;
    tokPos[tLen] = p;
    tLen++;
  };

  const insert = (p) => {
    if (p + 2 >= n) return;
    if (same1[p] >= 4 && p > 0 && data[p - 1] === data[p]) return;
    if (sameP !== null && p >= bpp && sameP[p - bpp] > 260 && sameP[p] > 260) return;
    const h = (((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) + (data[p] << 1) + (data[p + 2] << 8)) & HMASK;
    mfPrev[p & WMASK] = mfHead[h];
    mfHead[h] = p;
  };

  let bestLOut = 0;
  let bestDOut = 0;
  const findBest = (pos) => {
    bestLOut = 0;
    bestDOut = 0;
    const rem = n - pos;
    if (rem < 3) return;
    const maxL = rem < 258 ? rem : 258;
    const s1 = same1[pos];
    const b0 = data[pos];
    const minP = pos > WSIZE ? pos - WSIZE : 0;

    if (pos > minP && data[pos - 1] === b0 && s1 >= 3) {
      bestLOut = s1 < maxL ? s1 : maxL;
      bestDOut = 1;
      if (bestLOut === maxL) return;
    }
    if (sameP !== null && pos >= bpp + minP) {
      const sp = sameP[pos - bpp];
      if (sp > bestLOut && sp >= 3) {
        bestLOut = sp < maxL ? sp : maxL;
        bestDOut = bpp;
        if (bestLOut === maxL) return;
      }
    }
    if (sameRow !== null && pos - rowLen >= minP) {
      const sr = sameRow[pos] < maxL ? sameRow[pos] : maxL;
      if (sr > bestLOut && sr >= 3) {
        bestLOut = sr;
        bestDOut = rowLen;
        if (bestLOut === maxL) return;
      }
    }

    const b1 = data[pos + 1], b2 = data[pos + 2];
    const h = (((b0 << 10) ^ (b1 << 5) ^ b2) + (b0 << 1) + (b2 << 8)) & HMASK;
    let cur = mfHead[h];
    let chain = 32;
    let bestL = bestLOut > 2 ? bestLOut : 2;
    let bestD = bestDOut;
    let endByte = data[pos + bestL];

    while (cur >= minP && chain-- > 0) {
      if (data[cur + bestL] === endByte && data[cur] === b0 && data[cur + 1] === b1 && data[cur + 2] === b2) {
        let l = 3;
        while (l < maxL && data[cur + l] === data[pos + l]) l++;
        if (l > bestL) {
          bestL = l;
          bestD = pos - cur;
          if (bestL === maxL) break;
          endByte = data[pos + bestL];
        }
      }
      const nxt = mfPrev[cur & WMASK];
      if (nxt >= cur) break;
      cur = nxt;
    }

    if (bestL >= 3) {
      bestLOut = bestL;
      bestDOut = bestD;
    }
  };

  let i = 0;
  while (i < n) {
    findBest(i);
    const l1 = bestLOut, d1 = bestDOut;
    insert(i);
    if (l1 >= 3 && l1 < 48 && i + 1 < n) {
      findBest(i + 1);
      if (bestLOut > l1 + 1 || (bestLOut === l1 + 1 && bestDOut < (d1 >>> 2))) {
        pushTok(data[i], 0, i);
        i++;
        continue;
      }
    }
    if (l1 >= 3) {
      pushTok(l1, d1, i);
      const end = i + l1;
      if ((d1 === 1 || d1 === bpp) && l1 >= 32) {
        i = end;
      } else {
        for (let k = i + 1; k < end; k++) insert(k);
        i = end;
      }
    } else {
      pushTok(data[i], 0, i);
      i++;
    }
  }

  return {
    litLen: tokLitLen.subarray(0, tLen),
    dist: tokDist.subarray(0, tLen),
    pos: tokPos.subarray(0, tLen),
    length: tLen,
  };
}

// ---------------------------------------------------------------- Ultra-Fast Incremental Optimal Block Splitting

const bsLlL = new Int32Array(286);
const bsDL = new Int32Array(30);
const bsLlR = new Int32Array(286);
const bsDR = new Int32Array(30);
const bsLlTot = new Int32Array(286);
const bsDTot = new Int32Array(30);

function countRange(litLen, dist, start, end, llOut, dOut) {
  llOut.fill(0);
  dOut.fill(0);
  llOut[256] = 1;
  let exBits = 0;
  for (let i = start; i < end; i++) {
    const d = dist[i];
    const ll = litLen[i];
    if (d === 0) {
      llOut[ll]++;
    } else {
      llOut[LEN_TO_SYM[ll]]++;
      const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
      dOut[ds]++;
      exBits += LEN_TO_EXBITS[ll] + DIST_EXTRA[ds];
    }
  }
  return exBits;
}

function estimateSliceBits(litLen, dist, pos, totalBytes, start, end, fastOnly = true) {
  const ex = countRange(litLen, dist, start, end, bsLlL, bsDL);
  const rawBytes = (end < pos.length ? pos[end] : totalBytes) - pos[start];
  return evalAutoBlockBits(bsLlL, bsDL, ex, rawBytes, fastOnly);
}

function findBestSplitPoint(litLen, dist, pos, totalBytes, start, end) {
  const minBlock = 256;
  if (end - start < minBlock * 2) return { split: -1, cost: 1e18 };

  const totEx = countRange(litLen, dist, start, end, bsLlTot, bsDTot);
  const segEndByte = end < pos.length ? pos[end] : totalBytes;
  const segStartByte = pos[start];

  let lo = start + minBlock;
  let hi = end - minBlock;
  let bestPos = -1;
  let bestVal = 1e18;

  const N = 9;
  const pts = new Int32Array(N);

  let baseIdx = start;
  const baseLl = new Int32Array(286);
  const baseD = new Int32Array(30);
  baseLl[256] = 1;
  let baseEx = 0;

  const advance = (from, to, ll, dArr) => {
    let ex = 0;
    for (let i = from; i < to; i++) {
      const d = dist[i];
      const v = litLen[i];
      if (d === 0) ll[v]++;
      else {
        ll[LEN_TO_SYM[v]]++;
        const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
        dArr[ds]++;
        ex += LEN_TO_EXBITS[v] + DIST_EXTRA[ds];
      }
    }
    return ex;
  };

  while (hi - lo > 24) {
    baseEx += advance(baseIdx, lo, baseLl, baseD);
    baseIdx = lo;

    bsLlL.set(baseLl);
    bsDL.set(baseD);
    let curExL = baseEx;
    let cur = lo;

    let bestIdx = 0;
    let localBest = 1e18;

    for (let k = 0; k < N; k++) {
      const p = lo + Math.floor(((hi - lo) * (k + 1)) / (N + 1));
      pts[k] = p;
      curExL += advance(cur, p, bsLlL, bsDL);
      cur = p;

      for (let s = 0; s < 286; s++) bsLlR[s] = bsLlTot[s] - bsLlL[s];
      bsLlR[256] = 1;
      for (let s = 0; s < 30; s++) bsDR[s] = bsDTot[s] - bsDL[s];
      const curExR = totEx - curExL;

      const rawL = pos[p] - segStartByte;
      const rawR = segEndByte - pos[p];
      const v = estimateSplitSearchBits(bsLlL, bsDL, curExL, rawL) + estimateSplitSearchBits(bsLlR, bsDR, curExR, rawR);
      if (v < localBest) { localBest = v; bestIdx = k; }
      if (v < bestVal) { bestVal = v; bestPos = p; }
    }

    const newLo = bestIdx > 0 ? pts[bestIdx - 1] : lo;
    const newHi = bestIdx < N - 1 ? pts[bestIdx + 1] : hi;
    if (newLo === lo && newHi === hi) break;
    lo = newLo;
    hi = newHi;
  }

  // Fine incremental sweep across [lo..hi] (< 0.3ms with entropy proxy).
  baseEx += advance(baseIdx, lo, baseLl, baseD);
  bsLlL.set(baseLl);
  bsDL.set(baseD);
  let curExL = baseEx;
  let cur = lo;
  const step = Math.max(1, (hi - lo) >>> 3);
  for (let p = lo; p <= hi; p += step) {
    curExL += advance(cur, p, bsLlL, bsDL);
    cur = p;
    for (let s = 0; s < 286; s++) bsLlR[s] = bsLlTot[s] - bsLlL[s];
    bsLlR[256] = 1;
    for (let s = 0; s < 30; s++) bsDR[s] = bsDTot[s] - bsDL[s];
    const v = estimateSplitSearchBits(bsLlL, bsDL, curExL, pos[p] - segStartByte) +
              estimateSplitSearchBits(bsLlR, bsDR, totEx - curExL, segEndByte - pos[p]);
    if (v < bestVal) { bestVal = v; bestPos = p; }
  }

  if (bestPos < 0) bestPos = (lo + hi) >>> 1;
  const exactCost =
    estimateSliceBits(litLen, dist, pos, totalBytes, start, bestPos, true) +
    estimateSliceBits(litLen, dist, pos, totalBytes, bestPos, end, true);
  return { split: bestPos, cost: exactCost };
}

function splitLz77Blocks(litLen, dist, pos, totalBytes, maxBlocks) {
  const n = litLen.length;
  if (n < 600 || maxBlocks <= 1) return [0, n];

  const splits = [0, n];
  const done = new Set();

  while (splits.length - 1 < maxBlocks) {
    let bestGain = 16;
    let bestSplit = -1;
    let bestSegIdx = -1;

    for (let s = 0; s < splits.length - 1; s++) {
      const a = splits[s], b = splits[s + 1];
      const key = `${a}:${b}`;
      if (done.has(key)) continue;
      if (b - a < 512) { done.add(key); continue; }
      const orig = estimateSliceBits(litLen, dist, pos, totalBytes, a, b, true);
      const { split, cost } = findBestSplitPoint(litLen, dist, pos, totalBytes, a, b);
      const gain = orig - cost;
      if (gain > bestGain) {
        bestGain = gain;
        bestSplit = split;
        bestSegIdx = s;
      } else {
        done.add(key);
      }
    }
    if (bestSplit < 0) break;
    splits.splice(bestSegIdx + 1, 0, bestSplit);
  }

  return splits;
}

// ---------------------------------------------------------------- Int32 Fixed-Point Optimal LZ77 DP with Exact O(1) Pareto-Frontier 258-Jump

const COST_SCALE = 64;
const INF_COST = 0x70000000;
const DUMMY_U16 = new Uint16Array(1);
const FAST_SPARSE = new Int32Array([18, 26, 42, 66, 98, 130, 194, 257]);

// Extracted monomorphic DP kernel (zero closures, zero polymorphic null checks -> stays TurboFan-compiled!).
function runDpPass(
  B, blockStart, data, bpp, hasSameP,
  mOff, mLen, mDist,
  jumpDist, jumpRem, same1, sameP,
  llCostI, lenTotalCostI, dSymTotalCostI,
  dpCost, dpLen, dpDist,
  denseLimit, exactDense, fastIter,
) {
  dpCost.fill(INF_COST);
  dpCost[0] = 0;

  for (let i = 0; i < B; i++) {
    // EXACT O(1) PARETO-FRONTIER 258-JUMP across verified >520-byte period-1 / period-bpp runs!
    const jd = jumpDist[i];
    if (jd !== 0) {
      const rem = jumpRem[i];
      const K = ((rem - 260) / 258) | 0;
      if (K >= 1) {
        const jds = jd <= 256 ? DIST_SYM_LO[jd] : DIST_SYM_HI[(jd - 1) >>> 7];
        const jumpSpan = K * 258;
        const stepCost = K * (lenTotalCostI[258] + dSymTotalCostI[jds]);
        const encK = 0x8000 | K;
        let limitC = INF_COST;
        for (let k = 257; k >= 0; k--) {
          const c0 = dpCost[i + k];
          if (c0 < limitC) {
            const nextLim = c0 + 768;
            if (nextLim < limitC) limitC = nextLim;
            const dest = i + k + jumpSpan;
            const cc = c0 + stepCost;
            if (cc < dpCost[dest]) {
              dpCost[dest] = cc;
              dpLen[dest] = encK;
              dpDist[dest] = jd;
            }
          }
        }
        i += jumpSpan - 1;
        continue;
      }
    }

    const base = dpCost[i];
    if (base === INF_COST) continue;
    const pos = blockStart + i;
    const cLit = base + llCostI[data[pos]];
    if (cLit < dpCost[i + 1]) {
      dpCost[i + 1] = cLit;
      dpLen[i + 1] = 1;
      dpDist[i + 1] = 0;
    }

    const pStart = mOff[i];
    const pEnd = mOff[i + 1];
    if (pStart === pEnd) continue;

    // Exact single-entry 258-run fast-path near run tail where K < 1.
    if (pEnd - pStart === 1 && mLen[pStart] === 258) {
      const d0 = mDist[pStart];
      if ((d0 === 1 && same1[pos] > 264) || (hasSameP !== 0 && d0 === bpp && pos >= bpp && sameP[pos - bpp] > 264)) {
        const c258 = base + lenTotalCostI[258] + dSymTotalCostI[DIST_SYM_LO[d0]];
        if (c258 < dpCost[i + 258]) {
          dpCost[i + 258] = c258;
          dpLen[i + 258] = 258;
          dpDist[i + 258] = d0;
        }
        continue;
      }
    }

    let prevL = 2;
    for (let p = pStart; p < pEnd; p++) {
      const ml = mLen[p];
      const d = mDist[p];
      const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
      const dc = base + dSymTotalCostI[ds];

      if (fastIter !== 0) {
        const lim = prevL + 6 < ml ? prevL + 6 : ml;
        for (let l = prevL + 1; l <= lim; l++) {
          const c = dc + lenTotalCostI[l];
          const nxt = i + l;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
        }
        if (ml > lim) {
          for (let s = 0; s < 8; s++) {
            const l = FAST_SPARSE[s];
            if (l <= lim) continue;
            if (l >= ml - 1) break;
            const c = dc + lenTotalCostI[l];
            const nxt = i + l;
            if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
          }
          const c = dc + lenTotalCostI[ml];
          const nxt = i + ml;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = ml; dpDist[nxt] = d; }
        }
      } else if (exactDense !== 0 || ml - prevL <= denseLimit) {
        for (let l = prevL + 1; l <= ml; l++) {
          const c = dc + lenTotalCostI[l];
          const nxt = i + l;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
        }
      } else {
        const loEnd = ml < denseLimit ? ml : denseLimit;
        for (let l = prevL + 1; l <= loEnd; l++) {
          const c = dc + lenTotalCostI[l];
          const nxt = i + l;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
        }
        for (let s = 0; s < 17; s++) {
          const l = SPARSE_LENS[s];
          if (l <= loEnd || l <= prevL) continue;
          if (l >= ml - 2) break;
          const c = dc + lenTotalCostI[l];
          const nxt = i + l;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
        }
        const tailStart = ml - 2 > prevL + 1 ? ml - 2 : prevL + 1;
        for (let l = tailStart; l <= ml; l++) {
          const c = dc + lenTotalCostI[l];
          const nxt = i + l;
          if (c < dpCost[nxt]) { dpCost[nxt] = c; dpLen[nxt] = l; dpDist[nxt] = d; }
        }
      }
      prevL = ml;
    }
  }
}

function optimalParseBlockWasm(
  eng, pWork, pData, pSame1, pSameP, pSameRow, pBlockScratch,
  data, same1, sameP, sameRow,
  blockStart, blockEnd, bpp, rowLen, iterations, maxChain, denseLimit = 16, exactLastPass = false, denseDP = false,
) {
  const B = blockEnd - blockStart;
  if (B === 0) {
    return { litLen: new Uint16Array(0), dist: new Uint16Array(0), length: 0, bits: 10, rawStart: blockStart, rawEnd: blockEnd };
  }

  const align4 = (x) => (x + 3) & ~3;
  const hasSameP = sameP !== null ? 1 : 0;
  const hasSameRow = sameRow !== null ? 1 : 0;
  const dataLen = data.length;

  // Layout per-block arrays after pBlockScratch; grow maxMTop if a block has unusually dense Pareto chains.
  let maxMTop = Math.max(65536, B * 3);
  let pMOff, pJumpDist, pJumpRem, pDpCost, pDpLen, pDpDist, pMLen, pMDist, pMDistSym, mTop;
  while (true) {
    let off = pBlockScratch;
    pMOff = off; off = align4(off + (B + 1) * 4);
    pJumpDist = off; off = align4(off + B * 2 + 4);
    pJumpRem = off; off = align4(off + B * 2 + 4);
    pDpCost = off; off = align4(off + (B + 1) * 4);
    pDpLen = off; off = align4(off + (B + 1) * 2 + 4);
    pDpDist = off; off = align4(off + (B + 1) * 2 + 4);
    pMLen = off; off = align4(off + maxMTop * 2 + 4);
    pMDist = off; off = align4(off + maxMTop * 2 + 4);
    pMDistSym = off; off = align4(off + maxMTop + 4);
    eng.ensureBytes(off);
    mTop = eng.findMatches(
      B, blockStart, dataLen, bpp, rowLen, maxChain, hasSameP, hasSameRow, maxMTop,
      pData, pSame1, pSameP, pSameRow, pWork, pMOff, pMLen, pMDist, pMDistSym,
    );
    if (mTop >= 0) break;
    maxMTop *= 2;
  }

  // Write jumpDist & jumpRem directly into WASM memory!
  const memBuf = eng.mem.buffer;
  const memI32 = new Int32Array(memBuf);
  const memU16 = new Uint16Array(memBuf);
  const jDistView = memU16.subarray(pJumpDist >>> 1, (pJumpDist >>> 1) + B);
  const jRemView = memU16.subarray(pJumpRem >>> 1, (pJumpRem >>> 1) + B);
  jDistView.fill(0);
  jRemView.fill(0);

  const samePArr = sameP !== null ? sameP : DUMMY_U16;
  let r1 = 0, rP = 0;
  for (let i = 0; i < B; i++) {
    const pos = blockStart + i;
    r1 = (i > 0 && data[pos] === data[pos - 1]) ? r1 + 1 : 1;
    rP = (hasSameP !== 0 && i >= bpp && data[pos] === data[pos - bpp]) ? rP + 1 : 0;

    const leftB = B - i;
    if (leftB >= 520) {
      if (r1 >= 2 && same1[pos] >= 520) {
        jDistView[i] = 1;
        jRemView[i] = same1[pos] < leftB ? same1[pos] : leftB;
      } else if (hasSameP !== 0 && rP >= 1 && samePArr[pos - bpp] >= 528 && leftB >= 528) {
        jDistView[i] = bpp;
        const spLim = samePArr[pos - bpp] - 8;
        jRemView[i] = spLim < leftB ? spLim : leftB;
      }
    }
  }

  const dpLen = memU16.subarray(pDpLen >>> 1, (pDpLen >>> 1) + B + 1);
  const dpDist = memU16.subarray(pDpDist >>> 1, (pDpDist >>> 1) + B + 1);
  const llCostOut = memI32.subarray((pWork + OFF_LL_COST) >>> 2, ((pWork + OFF_LL_COST) >>> 2) + 286);
  const lenCostOut = memI32.subarray((pWork + OFF_LEN_COST) >>> 2, ((pWork + OFF_LEN_COST) >>> 2) + 259);
  const dSymCostOut = memI32.subarray((pWork + OFF_DSYM_COST) >>> 2, ((pWork + OFF_DSYM_COST) >>> 2) + 30);

  const llCostF = new Float64Array(286);
  const dCostF = new Float64Array(30);
  const prevLlCostF = new Float64Array(286);
  const prevDCostF = new Float64Array(30);

  const llFreq = new Int32Array(286);
  const dFreq = new Int32Array(30);
  const bestLlFreq = new Int32Array(286);
  const bestDFreq = new Int32Array(30);
  const llLens = new Uint8Array(286);
  const dLens = new Uint8Array(30);

  const rawFreq = new Int32Array(256);
  for (let i = 0; i < B; i++) rawFreq[data[blockStart + i]]++;
  const logB = Math.log2(B + 128);
  for (let b = 0; b < 256; b++) {
    llCostF[b] = Math.max(1.2, Math.min(13.0, logB - Math.log2(rawFreq[b] + 0.5)));
  }
  llCostF[256] = 12.0;
  for (let s = 257; s < 286; s++) llCostF[s] = 7.5;
  for (let s = 0; s < 30; s++) dCostF[s] = 5.5;

  let bestBits = 1e18;
  let bestLitLen = null;
  let bestDist = null;
  let bestTokLen = 0;
  let staleCount = 0;

  let rngState = (0x9e3779b9 ^ (B * 2654435761) ^ (blockStart * 2246822519)) >>> 0;
  if (rngState === 0) rngState = 1;
  const nextRand = () => {
    rngState ^= rngState << 13;
    rngState ^= rngState >>> 17;
    rngState ^= rngState << 5;
    return (rngState >>> 0) / 4294967296;
  };

  const revLL = new Uint16Array(B);
  const revD = new Uint16Array(B);
  const midBasinIter = iterations >= 16 ? Math.floor(iterations * 0.52) : -1;

  for (let iter = 0; iter < iterations; iter++) {
    for (let s = 0; s < 286; s++) llCostOut[s] = Math.round(llCostF[s] * COST_SCALE);
    for (let l = 3; l <= 258; l++) {
      lenCostOut[l] = Math.round((llCostF[LEN_TO_SYM[l]] + LEN_TO_EXBITS[l]) * COST_SCALE);
    }
    for (let s = 0; s < 30; s++) {
      dSymCostOut[s] = Math.round((dCostF[s] + DIST_EXTRA[s]) * COST_SCALE);
    }

    eng.runDp(
      B, blockStart, bpp, hasSameP,
      denseLimit,
      (exactLastPass && iter === iterations - 1) ? 1 : 0,
      denseDP ? 0 : (iter < iterations - 6 ? 1 : 0),
      pData, pSame1, pSameP, pWork,
      pMOff, pMLen, pMDist, pMDistSym,
      pJumpDist, pJumpRem,
      pDpCost, pDpLen, pDpDist,
    );

    llFreq.fill(0);
    dFreq.fill(0);
    llFreq[256] = 1;
    let extraBits = 0;
    let tokCnt = 0;
    for (let cur = B; cur > 0; ) {
      const l = dpLen[cur];
      const d = dpDist[cur];
      if (l >= 0x8000) {
        let st = l & 0x7fff;
        const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
        llFreq[285] += st;
        dFreq[ds] += st;
        extraBits += st * DIST_EXTRA[ds];
        cur -= st * 258;
        while (st-- > 0) {
          revLL[tokCnt] = 258;
          revD[tokCnt] = d;
          tokCnt++;
        }
        continue;
      }
      if (d === 0) {
        const lit = data[blockStart + cur - 1];
        revLL[tokCnt] = lit;
        revD[tokCnt] = 0;
        llFreq[lit]++;
        cur -= 1;
      } else {
        revLL[tokCnt] = l;
        revD[tokCnt] = d;
        llFreq[LEN_TO_SYM[l]]++;
        const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
        dFreq[ds]++;
        extraBits += LEN_TO_EXBITS[l] + DIST_EXTRA[ds];
        cur -= l;
      }
      tokCnt++;
    }

    const fullCheck = (iter === 0 || iter >= iterations - 4 || (iter & 1) === 1);
    const dynBits = evalDynamicTree(llFreq, dFreq, extraBits, !fullCheck).bits;
    const fixBits = evalFixedBits(llFreq, dFreq, extraBits);
    const curBits = dynBits < fixBits ? dynBits : fixBits;

    if (curBits < bestBits) {
      bestBits = curBits;
      bestTokLen = tokCnt;
      bestLlFreq.set(llFreq);
      bestDFreq.set(dFreq);
      staleCount = 0;
      if (bestLitLen === null || bestLitLen.length < tokCnt) {
        bestLitLen = new Uint16Array(tokCnt);
        bestDist = new Uint16Array(tokCnt);
      }
      for (let k = 0; k < tokCnt; k++) {
        bestLitLen[k] = revLL[tokCnt - 1 - k];
        bestDist[k] = revD[tokCnt - 1 - k];
      }
    } else {
      staleCount++;
    }

    if (iter + 1 >= iterations) break;

    prevLlCostF.set(llCostF);
    prevDCostF.set(dCostF);

    const isFinalPolish = (iter >= iterations - 4);
    const useExactInt = isFinalPolish || (iter >= 3 && iter % 3 === 0);
    const useBest = (iter === iterations - 2) || (staleCount >= 2 && !isFinalPolish);
    const srcLl = useBest ? bestLlFreq : llFreq;
    const srcD = useBest ? bestDFreq : dFreq;

    if (iter === midBasinIter && staleCount >= 1) {
      // Multi-basin restart: blend best costs with neutral fixed-Huffman model to escape local optima!
      for (let s = 0; s < 286; s++) llCostF[s] = 0.55 * llCostF[s] + 0.45 * FIXED_LL_LENS[s];
      for (let s = 0; s < 30; s++) dCostF[s] = 0.55 * dCostF[s] + 0.45 * 5.0;
      staleCount = 0;
      continue;
    }

    if (useExactInt) {
      buildLengthLimitedLengths(srcLl, 286, 15, llLens);
      buildLengthLimitedLengths(srcD, 30, 15, dLens);
      let maxLl = 1, maxD = 1;
      for (let s = 0; s < 286; s++) if (llLens[s] > maxLl) maxLl = llLens[s];
      for (let s = 0; s < 30; s++) if (dLens[s] > maxD) maxD = dLens[s];
      const missLl = Math.min(15.0, maxLl + 1.0);
      const missD = Math.min(15.0, maxD + 1.0);
      for (let s = 0; s < 286; s++) llCostF[s] = llLens[s] > 0 ? llLens[s] : missLl;
      for (let s = 0; s < 30; s++) dCostF[s] = dLens[s] > 0 ? dLens[s] : missD;
    } else {
      let sumLl = 0, sumD = 0;
      for (let s = 0; s < 286; s++) sumLl += srcLl[s];
      for (let s = 0; s < 30; s++) sumD += srcD[s];
      const invSumLl = sumLl > 0 ? Math.log2(sumLl) : 8;
      const invSumD = sumD > 0 ? Math.log2(sumD) : 5;
      const maxCostLl = Math.min(15.0, invSumLl + 1.0);
      const maxCostD = Math.min(15.0, invSumD + 1.0);
      for (let s = 0; s < 286; s++) {
        const f = srcLl[s];
        llCostF[s] = f > 0 ? Math.max(1.0, Math.min(15.0, invSumLl - Math.log2(f))) : maxCostLl;
      }
      for (let s = 0; s < 30; s++) {
        const f = srcD[s];
        dCostF[s] = f > 0 ? Math.max(1.0, Math.min(15.0, invSumD - Math.log2(f))) : maxCostD;
      }
    }

    if (!isFinalPolish && iter >= 4 && !useBest) {
      const alpha = 0.72;
      const beta = 1.0 - alpha;
      for (let s = 0; s < 286; s++) llCostF[s] = alpha * llCostF[s] + beta * prevLlCostF[s];
      for (let s = 0; s < 30; s++) dCostF[s] = alpha * dCostF[s] + beta * prevDCostF[s];
    }

    if (!isFinalPolish && iter >= 4 && iter < iterations - 4) {
      const amp = useBest ? 0.75 : (iter >= iterations - 6 ? 0.20 : 0.42);
      const prob = useBest ? 0.14 : 0.08;
      for (let s = 0; s < 286; s++) {
        if (nextRand() < prob) llCostF[s] = Math.max(1.0, llCostF[s] + (nextRand() - 0.5) * amp);
      }
      for (let s = 0; s < 30; s++) {
        if (nextRand() < prob * 1.4) dCostF[s] = Math.max(1.0, dCostF[s] + (nextRand() - 0.5) * amp);
      }
      if (useBest) staleCount = 0;
    }
  }

  return {
    litLen: bestLitLen.subarray(0, bestTokLen),
    dist: bestDist.subarray(0, bestTokLen),
    length: bestTokLen,
    bits: bestBits,
    rawStart: blockStart,
    rawEnd: blockEnd,
  };
}

function optimalParseBlock(data, same1, sameP, sameRow, blockStart, blockEnd, bpp, rowLen, iterations, maxChain, denseLimit = 16, exactLastPass = false) {
  const B = blockEnd - blockStart;
  if (B === 0) {
    return { litLen: new Uint16Array(0), dist: new Uint16Array(0), length: 0, bits: 10, rawStart: blockStart, rawEnd: blockEnd };
  }

  const { mOff, mLen, mDist } = buildBlockMatches(data, same1, sameP, sameRow, blockStart, blockEnd, bpp, rowLen, maxChain);

  // Precompute jump-eligibility arrays ONCE per block (ONLY period-1 and period-bpp — NEVER sameRow!).
  // Safe as soon as r1 >= 2 (i > 0) or rP >= 1 (i >= bpp), since all earlier positions have already relaxed into [i..i+257]!
  const jumpDist = new Uint16Array(B);
  const jumpRem = new Uint16Array(B);
  const hasSameP = sameP !== null ? 1 : 0;
  const samePArr = sameP !== null ? sameP : DUMMY_U16;
  let r1 = 0, rP = 0;
  for (let i = 0; i < B; i++) {
    const pos = blockStart + i;
    r1 = (i > 0 && data[pos] === data[pos - 1]) ? r1 + 1 : 1;
    rP = (hasSameP !== 0 && i >= bpp && data[pos] === data[pos - bpp]) ? rP + 1 : 0;

    const leftB = B - i;
    if (leftB >= 520) {
      if (r1 >= 2 && same1[pos] >= 520) {
        jumpDist[i] = 1;
        jumpRem[i] = same1[pos] < leftB ? same1[pos] : leftB;
      } else if (hasSameP !== 0 && rP >= 1 && samePArr[pos - bpp] >= 528 && leftB >= 528) {
        jumpDist[i] = bpp;
        const spLim = samePArr[pos - bpp] - 8;
        jumpRem[i] = spLim < leftB ? spLim : leftB;
      }
    }
  }

  const dpCost = new Int32Array(B + 1);
  const dpLen = new Uint16Array(B + 1);
  const dpDist = new Uint16Array(B + 1);

  const llCostF = new Float64Array(286);
  const dCostF = new Float64Array(30);
  const prevLlCostF = new Float64Array(286);
  const prevDCostF = new Float64Array(30);

  const llCostI = new Int32Array(286);
  const lenTotalCostI = new Int32Array(259);
  const dSymTotalCostI = new Int32Array(30);

  const llFreq = new Int32Array(286);
  const dFreq = new Int32Array(30);
  const bestLlFreq = new Int32Array(286);
  const bestDFreq = new Int32Array(30);
  const llLens = new Uint8Array(286);
  const dLens = new Uint8Array(30);

  const rawFreq = new Int32Array(256);
  for (let i = 0; i < B; i++) rawFreq[data[blockStart + i]]++;
  const logB = Math.log2(B + 128);
  for (let b = 0; b < 256; b++) {
    llCostF[b] = Math.max(1.2, Math.min(13.0, logB - Math.log2(rawFreq[b] + 0.5)));
  }
  llCostF[256] = 12.0;
  for (let s = 257; s < 286; s++) llCostF[s] = 7.5;
  for (let s = 0; s < 30; s++) dCostF[s] = 5.5;

  let bestBits = 1e18;
  let bestLitLen = null;
  let bestDist = null;
  let bestTokLen = 0;
  let staleCount = 0;

  let rngState = (0x9e3779b9 ^ (B * 2654435761) ^ (blockStart * 2246822519)) >>> 0;
  if (rngState === 0) rngState = 1;
  const nextRand = () => {
    rngState ^= rngState << 13;
    rngState ^= rngState >>> 17;
    rngState ^= rngState << 5;
    return (rngState >>> 0) / 4294967296;
  };

  const revLL = new Uint16Array(B);
  const revD = new Uint16Array(B);

  for (let iter = 0; iter < iterations; iter++) {
    for (let s = 0; s < 286; s++) llCostI[s] = Math.round(llCostF[s] * COST_SCALE);
    for (let l = 3; l <= 258; l++) {
      lenTotalCostI[l] = Math.round((llCostF[LEN_TO_SYM[l]] + LEN_TO_EXBITS[l]) * COST_SCALE);
    }
    for (let s = 0; s < 30; s++) {
      dSymTotalCostI[s] = Math.round((dCostF[s] + DIST_EXTRA[s]) * COST_SCALE);
    }

    runDpPass(
      B, blockStart, data, bpp, hasSameP,
      mOff, mLen, mDist,
      jumpDist, jumpRem, same1, samePArr,
      llCostI, lenTotalCostI, dSymTotalCostI,
      dpCost, dpLen, dpDist,
      denseLimit,
      (exactLastPass && iter === iterations - 1) ? 1 : 0,
      iter < iterations - 4 ? 1 : 0,
    );

    llFreq.fill(0);
    dFreq.fill(0);
    llFreq[256] = 1;
    let extraBits = 0;
    let tokCnt = 0;
    for (let cur = B; cur > 0; ) {
      const l = dpLen[cur];
      const d = dpDist[cur];
      if (l >= 0x8000) {
        let st = l & 0x7fff;
        const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
        llFreq[285] += st;
        dFreq[ds] += st;
        extraBits += st * DIST_EXTRA[ds];
        cur -= st * 258;
        while (st-- > 0) {
          revLL[tokCnt] = 258;
          revD[tokCnt] = d;
          tokCnt++;
        }
        continue;
      }
      if (d === 0) {
        const lit = data[blockStart + cur - 1];
        revLL[tokCnt] = lit;
        revD[tokCnt] = 0;
        llFreq[lit]++;
        cur -= 1;
      } else {
        revLL[tokCnt] = l;
        revD[tokCnt] = d;
        llFreq[LEN_TO_SYM[l]]++;
        const ds = d <= 256 ? DIST_SYM_LO[d] : DIST_SYM_HI[(d - 1) >>> 7];
        dFreq[ds]++;
        extraBits += LEN_TO_EXBITS[l] + DIST_EXTRA[ds];
        cur -= l;
      }
      tokCnt++;
    }

    const fullCheck = (iter === 0 || iter >= iterations - 3 || (iter & 1) === 1);
    const dynBits = evalDynamicTree(llFreq, dFreq, extraBits, !fullCheck).bits;
    const fixBits = evalFixedBits(llFreq, dFreq, extraBits);
    const curBits = dynBits < fixBits ? dynBits : fixBits;

    if (curBits < bestBits) {
      bestBits = curBits;
      bestTokLen = tokCnt;
      bestLlFreq.set(llFreq);
      bestDFreq.set(dFreq);
      staleCount = 0;
      if (bestLitLen === null || bestLitLen.length < tokCnt) {
        bestLitLen = new Uint16Array(tokCnt);
        bestDist = new Uint16Array(tokCnt);
      }
      for (let k = 0; k < tokCnt; k++) {
        bestLitLen[k] = revLL[tokCnt - 1 - k];
        bestDist[k] = revD[tokCnt - 1 - k];
      }
    } else {
      staleCount++;
    }

    if (iter + 1 >= iterations) break;

    prevLlCostF.set(llCostF);
    prevDCostF.set(dCostF);

    const isFinalPolish = (iter >= iterations - 3);
    const useExactInt = isFinalPolish || (iter >= 3 && iter % 3 === 0);
    const useBest = (iter === iterations - 2) || (staleCount >= 2 && !isFinalPolish);
    const srcLl = useBest ? bestLlFreq : llFreq;
    const srcD = useBest ? bestDFreq : dFreq;

    if (useExactInt) {
      buildLengthLimitedLengths(srcLl, 286, 15, llLens);
      buildLengthLimitedLengths(srcD, 30, 15, dLens);
      let maxLl = 1, maxD = 1;
      for (let s = 0; s < 286; s++) if (llLens[s] > maxLl) maxLl = llLens[s];
      for (let s = 0; s < 30; s++) if (dLens[s] > maxD) maxD = dLens[s];
      const missLl = Math.min(15.0, maxLl + 1.0);
      const missD = Math.min(15.0, maxD + 1.0);
      for (let s = 0; s < 286; s++) llCostF[s] = llLens[s] > 0 ? llLens[s] : missLl;
      for (let s = 0; s < 30; s++) dCostF[s] = dLens[s] > 0 ? dLens[s] : missD;
    } else {
      let sumLl = 0, sumD = 0;
      for (let s = 0; s < 286; s++) sumLl += srcLl[s];
      for (let s = 0; s < 30; s++) sumD += srcD[s];
      const invSumLl = sumLl > 0 ? Math.log2(sumLl) : 8;
      const invSumD = sumD > 0 ? Math.log2(sumD) : 5;
      const maxCostLl = Math.min(15.0, invSumLl + 1.0);
      const maxCostD = Math.min(15.0, invSumD + 1.0);
      for (let s = 0; s < 286; s++) {
        const f = srcLl[s];
        llCostF[s] = f > 0 ? Math.max(1.0, Math.min(15.0, invSumLl - Math.log2(f))) : maxCostLl;
      }
      for (let s = 0; s < 30; s++) {
        const f = srcD[s];
        dCostF[s] = f > 0 ? Math.max(1.0, Math.min(15.0, invSumD - Math.log2(f))) : maxCostD;
      }
    }

    if (!isFinalPolish && iter >= 4 && !useBest) {
      const alpha = 0.72;
      const beta = 1.0 - alpha;
      for (let s = 0; s < 286; s++) llCostF[s] = alpha * llCostF[s] + beta * prevLlCostF[s];
      for (let s = 0; s < 30; s++) dCostF[s] = alpha * dCostF[s] + beta * prevDCostF[s];
    }

    if (!isFinalPolish && iter >= 4 && iter < iterations - 3) {
      const amp = useBest ? 0.75 : (iter >= iterations - 5 ? 0.20 : 0.42);
      const prob = useBest ? 0.14 : 0.08;
      for (let s = 0; s < 286; s++) {
        if (nextRand() < prob) llCostF[s] = Math.max(1.0, llCostF[s] + (nextRand() - 0.5) * amp);
      }
      for (let s = 0; s < 30; s++) {
        if (nextRand() < prob * 1.4) dCostF[s] = Math.max(1.0, dCostF[s] + (nextRand() - 0.5) * amp);
      }
      if (useBest) staleCount = 0;
    }
  }

  return {
    litLen: bestLitLen.subarray(0, bestTokLen),
    dist: bestDist.subarray(0, bestTokLen),
    length: bestTokLen,
    bits: bestBits,
    rawStart: blockStart,
    rawEnd: blockEnd,
  };
}

// ---------------------------------------------------------------- Emit Optimal DEFLATE Block

function emitOptimalBlock(bw, data, rawStart, rawEnd, litLen, dist, tokStart, tokEnd, isFinal) {
  const llFreq = new Int32Array(286);
  const dFreq = new Int32Array(30);
  llFreq[256] = 1;
  let extraBits = 0;
  for (let i = tokStart; i < tokEnd; i++) {
    const d = dist[i];
    const ll = litLen[i];
    if (d === 0) llFreq[ll]++;
    else {
      llFreq[LEN_TO_SYM[ll]]++;
      const ds = distSym(d);
      dFreq[ds]++;
      extraBits += LEN_TO_EXBITS[ll] + DIST_EXTRA[ds];
    }
  }

  const dyn = evalDynamicTree(llFreq, dFreq, extraBits, false);
  const fixBits = evalFixedBits(llFreq, dFreq, extraBits);
  const rawLen = rawEnd - rawStart;
  const padBits = (8 - ((bw.bitCount + 3) & 7)) & 7;
  const storedBlocks = Math.max(1, Math.ceil(rawLen / 65535));
  const stoBits = 3 + padBits + storedBlocks * 32 + (storedBlocks - 1) * 8 + rawLen * 8;

  if (stoBits <= dyn.bits && stoBits <= fixBits) {
    let off = rawStart;
    let rem = rawLen;
    while (rem > 0 || off === rawStart) {
      const chunk = rem > 65535 ? 65535 : rem;
      const last = isFinal && (rem <= 65535);
      bw.writeBits(last ? 1 : 0, 1);
      bw.writeBits(0, 2);
      bw.alignByte();
      bw.writeBits(chunk & 0xff, 8);
      bw.writeBits((chunk >>> 8) & 0xff, 8);
      const nlen = (~chunk) & 0xffff;
      bw.writeBits(nlen & 0xff, 8);
      bw.writeBits((nlen >>> 8) & 0xff, 8);
      if (chunk > 0) bw.writeRawBytes(data, off, chunk);
      off += chunk;
      rem -= chunk;
      if (rem === 0) break;
    }
    return;
  }

  if (fixBits <= dyn.bits) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2);
    const llCodes = new Uint16Array(288);
    const dCodes = new Uint16Array(30);
    buildCanonicalCodes(FIXED_LL_LENS, 288, llCodes);
    buildCanonicalCodes(FIXED_D_LENS, 30, dCodes);
    for (let i = tokStart; i < tokEnd; i++) {
      const d = dist[i];
      const ll = litLen[i];
      if (d === 0) {
        bw.writeBits(llCodes[ll], FIXED_LL_LENS[ll]);
      } else {
        const ls = LEN_TO_SYM[ll];
        bw.writeBits(llCodes[ls], FIXED_LL_LENS[ls]);
        const leb = LEN_TO_EXBITS[ll];
        if (leb > 0) bw.writeBits(LEN_TO_EXVAL[ll], leb);
        const ds = distSym(d);
        bw.writeBits(dCodes[ds], 5);
        const deb = DIST_EXTRA[ds];
        if (deb > 0) bw.writeBits(d - DIST_BASE[ds], deb);
      }
    }
    bw.writeBits(llCodes[256], FIXED_LL_LENS[256]);
    return;
  }

  const replace285 = (dyn.mode === 2 || dyn.mode === 3);
  const smoothDiff = (dyn.mode === 1 || dyn.mode === 3) ? 4 : dyn.mode === 4 ? 8 : 0;

  const lf = new Int32Array(286);
  lf.set(llFreq);
  let trueExtra = extraBits;
  if (replace285) {
    trueExtra += lf[285] * 5;
    lf[284] += lf[285];
    lf[285] = 0;
  }
  const treeLf = new Int32Array(286);
  const treeDf = new Int32Array(30);
  if (smoothDiff > 0) {
    optimizeCountsForRle(lf, 286, treeLf, smoothDiff);
    optimizeCountsForRle(dFreq, 30, treeDf, smoothDiff);
  } else {
    treeLf.set(lf);
    treeDf.set(dFreq);
  }

  const llLens = new Uint8Array(286);
  const dLens = new Uint8Array(30);
  buildLengthLimitedLengths(treeLf, 286, 15, llLens);
  buildLengthLimitedLengths(treeDf, 30, 15, dLens);

  let hlit = 257;
  for (let i = 285; i >= 257; i--) { if (llLens[i] > 0) { hlit = i + 1; break; } }
  let hdist = 1;
  for (let i = 29; i >= 1; i--) { if (dLens[i] > 0) { hdist = i + 1; break; } }

  deflOptSwapLengths(llLens, hlit, dLens, hdist, lf, dFreq, trueExtra);

  const hdr = encodeRleDp(llLens, hlit, dLens, hdist, true, 4);
  const clCodes = new Uint16Array(19);
  buildCanonicalCodes(hdr.clLens, 19, clCodes);
  const llCodes = new Uint16Array(286);
  const dCodes = new Uint16Array(30);
  buildCanonicalCodes(llLens, 286, llCodes);
  buildCanonicalCodes(dLens, 30, dCodes);

  bw.writeBits(isFinal ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(hlit - 257, 5);
  bw.writeBits(hdist - 1, 5);
  bw.writeBits(hdr.hclen - 4, 4);
  for (let k = 0; k < hdr.hclen; k++) {
    bw.writeBits(hdr.clLens[CL_ORDER[k]], 3);
  }
  for (let i = 0; i < hdr.tokLen; i++) {
    const sym = hdr.tokSym[i];
    bw.writeBits(clCodes[sym], hdr.clLens[sym]);
    if (sym === 16) bw.writeBits(hdr.tokEx[i], 2);
    else if (sym === 17) bw.writeBits(hdr.tokEx[i], 3);
    else if (sym === 18) bw.writeBits(hdr.tokEx[i], 7);
  }

  for (let i = tokStart; i < tokEnd; i++) {
    const d = dist[i];
    const ll = litLen[i];
    if (d === 0) {
      bw.writeBits(llCodes[ll], llLens[ll]);
    } else if (replace285 && ll === 258) {
      bw.writeBits(llCodes[284], llLens[284]);
      bw.writeBits(31, 5);
      const ds = distSym(d);
      bw.writeBits(dCodes[ds], dLens[ds]);
      const deb = DIST_EXTRA[ds];
      if (deb > 0) bw.writeBits(d - DIST_BASE[ds], deb);
    } else {
      const ls = LEN_TO_SYM[ll];
      bw.writeBits(llCodes[ls], llLens[ls]);
      const leb = LEN_TO_EXBITS[ll];
      if (leb > 0) bw.writeBits(LEN_TO_EXVAL[ll], leb);
      const ds = distSym(d);
      bw.writeBits(dCodes[ds], dLens[ds]);
      const deb = DIST_EXTRA[ds];
      if (deb > 0) bw.writeBits(d - DIST_BASE[ds], deb);
    }
  }
  bw.writeBits(llCodes[256], llLens[256]);
}

function encodeTokensToZlib(raw, allLL, allD, allPos, bSplits, totalToks) {
  const n = raw.length;
  const bw = new BitWriter(Math.max(4096, totalToks));
  bw.writeBits(0x78, 8);
  bw.writeBits(0xda, 8);

  const numBlocks = bSplits.length - 1;
  for (let b = 0; b < numBlocks; b++) {
    const t0 = bSplits[b];
    const t1 = bSplits[b + 1];
    const r0 = t0 < totalToks ? allPos[t0] : n;
    const r1 = t1 < totalToks ? allPos[t1] : n;
    emitOptimalBlock(bw, raw, r0, r1, allLL, allD, t0, t1, b === numBlocks - 1);
  }

  const body = bw.finish();
  const out = new Uint8Array(body.length + 4);
  out.set(body, 0);
  const adler = adler32(raw);
  out[body.length] = (adler >>> 24) & 0xff;
  out[body.length + 1] = (adler >>> 16) & 0xff;
  out[body.length + 2] = (adler >>> 8) & 0xff;
  out[body.length + 3] = adler & 0xff;
  return out;
}

// ---------------------------------------------------------------- Fast Block-Split Size Estimate

export function estimateSplitDeflateBytes(raw, { bpp = 1, rowLen = 1281, maxBlocks = 16 } = {}) {
  const n = raw.length;
  const same1 = computeSame1(raw);
  const sameP = computeSameP(raw, bpp);
  const sameRow = computeSameRow(raw, rowLen);
  const init = fastLazyLz77(raw, same1, sameP, sameRow, bpp, rowLen);
  const splits = splitLz77Blocks(init.litLen, init.dist, init.pos, n, maxBlocks);
  let totalBits = 16 + 32;
  for (let s = 0; s < splits.length - 1; s++) {
    totalBits += estimateSliceBits(init.litLen, init.dist, init.pos, n, splits[s], splits[s + 1], true);
  }
  return Math.ceil(totalBits / 8);
}

// ---------------------------------------------------------------- Top-Level Optimal Zlib Compressor

export function optimalDeflateZlib(
  raw,
  {
    bpp = 1,
    rowLen = 1281,
    iterations = 15,
    maxBlocks = 20,
    maxChain = 384,
    denseLimit = 16,
    exactLastPass = false,
    filter0Palette = null,
    denseDP = false,
  } = {},
) {
  const n = raw.length;
  const same1 = computeSame1(raw);
  const sameP = computeSameP(raw, bpp);
  const sameRow = computeSameRow(raw, rowLen);

  const init = fastLazyLz77(raw, same1, sameP, sameRow, bpp, rowLen);
  const tokSplits = splitLz77Blocks(init.litLen, init.dist, init.pos, n, maxBlocks);

  const byteSplits = [0];
  for (let s = 1; s < tokSplits.length - 1; s++) {
    const bp = init.pos[tokSplits[s]];
    if (bp > byteSplits[byteSplits.length - 1] && bp < n) byteSplits.push(bp);
  }
  byteSplits.push(n);

  // Upload image-wide data/same1/sameP/sameRow ONCE into WASM linear memory!
  const eng = getWasmEngine();
  const align4 = (x) => (x + 3) & ~3;
  let off = 0;
  const pWork = off; off += WORK_BYTES;
  const pData = off; off = align4(off + n + 8);
  const pSame1 = off; off = align4(off + n * 2 + 8);
  const pSameP = off; off = align4(off + (sameP !== null ? n * 2 + 8 : 8));
  const pSameRow = off; off = align4(off + (sameRow !== null ? n * 2 + 8 : 8));
  const pBlockScratch = off;
  eng.ensureBytes(pBlockScratch + 65536);
  {
    const buf = eng.mem.buffer;
    const u8 = new Uint8Array(buf);
    const u16 = new Uint16Array(buf);
    const i32 = new Int32Array(buf);
    u8.set(DIST_SYM_LO, pWork + OFF_DIST_SYM_LO);
    u8.set(DIST_SYM_HI, pWork + OFF_DIST_SYM_HI);
    i32.set(SPARSE_LENS, (pWork + OFF_SPARSE_LENS) >>> 2);
    i32.set(FAST_SPARSE, (pWork + OFF_FAST_SPARSE) >>> 2);
    u8.set(raw, pData);
    u16.set(same1, pSame1 >>> 1);
    if (sameP !== null) u16.set(sameP, pSameP >>> 1);
    if (sameRow !== null) u16.set(sameRow, pSameRow >>> 1);
  }

  const parsedBlocks = [];
  let totalToks = 0;
  for (let b = 0; b < byteSplits.length - 1; b++) {
    const bBytes = byteSplits[b + 1] - byteSplits[b];
    const t0 = tokSplits[b], t1 = tokSplits[b + 1];
    const bToks = t1 - t0;
    const avgTokLen = bToks > 0 ? bBytes / bToks : 100;
    const blkChain = avgTokLen < 4.5 ? Math.min(maxChain, 160) : avgTokLen < 12 ? Math.min(maxChain, 288) : maxChain;
    const blk = optimalParseBlockWasm(
      eng, pWork, pData, pSame1, pSameP, pSameRow, pBlockScratch,
      raw, same1, sameP, sameRow,
      byteSplits[b], byteSplits[b + 1], bpp, rowLen, iterations, blkChain, denseLimit, exactLastPass, denseDP,
    );
    parsedBlocks.push(blk);
    totalToks += blk.length;
  }

  const allLL = new Uint16Array(totalToks);
  const allD = new Uint16Array(totalToks);
  const allPos = new Int32Array(totalToks);
  const bSplits = [0];
  let cursor = 0;
  for (let b = 0; b < parsedBlocks.length; b++) {
    const blk = parsedBlocks[b];
    allLL.set(blk.litLen, cursor);
    allD.set(blk.dist, cursor);
    let p = blk.rawStart;
    for (let k = 0; k < blk.length; k++) {
      allPos[cursor + k] = p;
      p += blk.dist[k] === 0 ? 1 : blk.litLen[k];
    }
    cursor += blk.length;
    bSplits.push(cursor);
  }

  // Fast token-level post-parse re-split.
  if (bSplits.length - 1 < maxBlocks + 4) {
    let added = true;
    let extraSplits = 0;
    while (added && extraSplits < 4) {
      added = false;
      for (let s = 0; s < bSplits.length - 1; s++) {
        const a = bSplits[s], b = bSplits[s + 1];
        if (b - a < 1024) continue;
        const orig = estimateSliceBits(allLL, allD, allPos, n, a, b, true);
        const { split, cost } = findBestSplitPoint(allLL, allD, allPos, n, a, b);
        if (split > a && orig - cost > 24) {
          bSplits.splice(s + 1, 0, split);
          added = true;
          extraSplits++;
          break;
        }
      }
    }
  }

  // Merge adjacent blocks if merging saves bits.
  let merged = true;
  while (merged && bSplits.length > 2) {
    merged = false;
    for (let s = 1; s < bSplits.length - 1; s++) {
      const a = bSplits[s - 1], m = bSplits[s], b = bSplits[s + 1];
      const sep = estimateSliceBits(allLL, allD, allPos, n, a, m, true) + estimateSliceBits(allLL, allD, allPos, n, m, b, true);
      const tog = estimateSliceBits(allLL, allD, allPos, n, a, b, true);
      if (tog <= sep) {
        bSplits.splice(s, 1);
        merged = true;
        break;
      }
    }
  }

  // Fast boundary sliding.
  if (bSplits.length > 2) {
    const pairCostFast = (a, m, b) => {
      const exL = countRange(allLL, allD, a, m, bsLlL, bsDL);
      const exR = countRange(allLL, allD, m, b, bsLlR, bsDR);
      const rawL = allPos[m] - allPos[a];
      const rawR = (b < totalToks ? allPos[b] : n) - allPos[m];
      return evalAutoBlockBits(bsLlL, bsDL, exL, rawL, true) + evalAutoBlockBits(bsLlR, bsDR, exR, rawR, true);
    };
    for (let s = 1; s < bSplits.length - 1; s++) {
      const a = bSplits[s - 1], b = bSplits[s + 1];
      let m = bSplits[s];
      let bestC = pairCostFast(a, m, b);
      for (const delta of [128, 32, 8, 2]) {
        for (let step = 0; step < 2; step++) {
          let moved = false;
          for (const dir of [-1, 1]) {
            const cand = m + dir * delta;
            if (cand > a + 32 && cand < b - 32) {
              const c = pairCostFast(a, cand, b);
              if (c < bestC) { bestC = c; m = cand; moved = true; }
            }
          }
          if (!moved) break;
        }
      }
      bSplits[s] = m;
    }
  }

  let best = encodeTokensToZlib(raw, allLL, allD, allPos, bSplits, totalToks);
  let outPlte = filter0Palette ? filter0Palette.plte : null;
  let outTrns = filter0Palette ? filter0Palette.trns : null;

  // Zero-cost exact bijection trick for Filter-0 palette PNGs (both opaque and translucent!).
  if (filter0Palette !== null) {
    const K = filter0Palette.plte.length / 3;
    if (K > 2) {
      const T = filter0Palette.trns !== null ? filter0Palette.trns.length : 0;
      const litCnt = new Int32Array(K);
      for (let i = 0; i < totalToks; i++) {
        if (allD[i] === 0 && allLL[i] < K) litCnt[allLL[i]]++;
      }
      // Keep index 0 fixed (aligns with Filter-0 scanline byte 0x00), sort transparent [1..T-1] and opaque [max(1,T)..K-1] independently!
      const newOrder = new Uint8Array(K);
      newOrder[0] = 0;
      const sortRange = (lo, hi) => {
        const arr = [];
        for (let c = lo; c < hi; c++) arr.push(c);
        arr.sort((a, b) => litCnt[b] - litCnt[a] || a - b);
        for (let i = 0; i < arr.length; i++) newOrder[lo + i] = arr[i];
      };
      if (T > 2) sortRange(1, T);
      else if (T === 2) newOrder[1] = 1;
      const opLo = Math.max(1, T);
      if (K - opLo > 1) sortRange(opLo, K);
      else if (opLo < K) newOrder[opLo] = opLo;

      let changed = false;
      for (let i = 0; i < K; i++) if (newOrder[i] !== i) { changed = true; break; }
      if (changed) {
        const oldToNew = new Uint8Array(256);
        for (let i = 0; i < 256; i++) oldToNew[i] = i;
        for (let i = 0; i < K; i++) oldToNew[newOrder[i]] = i;

        const newPlte = new Uint8Array(K * 3);
        for (let i = 0; i < K; i++) {
          const oldC = newOrder[i];
          newPlte[i * 3] = filter0Palette.plte[oldC * 3];
          newPlte[i * 3 + 1] = filter0Palette.plte[oldC * 3 + 1];
          newPlte[i * 3 + 2] = filter0Palette.plte[oldC * 3 + 2];
        }
        let newTrns = null;
        if (T > 0) {
          newTrns = new Uint8Array(T);
          for (let i = 0; i < T; i++) newTrns[i] = filter0Palette.trns[newOrder[i]];
        }

        const newRaw = new Uint8Array(n);
        for (let i = 0; i < n; i++) newRaw[i] = oldToNew[raw[i]];
        const newLL = new Uint16Array(totalToks);
        for (let i = 0; i < totalToks; i++) {
          newLL[i] = allD[i] === 0 ? oldToNew[allLL[i]] : allLL[i];
        }
        const cand = encodeTokensToZlib(newRaw, newLL, allD, allPos, bSplits, totalToks);
        if (cand.length < best.length) {
          best = cand;
          outPlte = newPlte;
          outTrns = newTrns;
        }
      }
    }
  }

  // Only invoke zlib fallback on near-incompressible streams (never beats optimal DEFLATE on screenshots!).
  if (best.length > n * 0.85) {
    for (const strategy of [constants.Z_DEFAULT_STRATEGY, constants.Z_FILTERED]) {
      const z = deflateSync(raw, { level: 9, memLevel: 9, strategy });
      if (z.length < best.length) {
        best = new Uint8Array(z.buffer, z.byteOffset, z.length);
        outPlte = filter0Palette ? filter0Palette.plte : null;
        outTrns = filter0Palette ? filter0Palette.trns : null;
      }
    }
  }

  return filter0Palette !== null ? { idat: best, plte: outPlte, trns: outTrns } : best;
}
