import { inflateSync } from 'node:zlib';

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

// Slice-by-4 CRC-32 table for fast chunk sealing.
const CRC_T0 = new Uint32Array(256);
const CRC_T1 = new Uint32Array(256);
const CRC_T2 = new Uint32Array(256);
const CRC_T3 = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_T0[n] = c >>> 0;
}
for (let n = 0; n < 256; n++) {
  let c = CRC_T0[n];
  c = CRC_T0[c & 0xff] ^ (c >>> 8);
  CRC_T1[n] = c >>> 0;
  c = CRC_T0[c & 0xff] ^ (c >>> 8);
  CRC_T2[n] = c >>> 0;
  c = CRC_T0[c & 0xff] ^ (c >>> 8);
  CRC_T3[n] = c >>> 0;
}

export function crc32(bytes, start = 0, end = bytes.length) {
  let c = 0xffffffff;
  let i = start;
  const end4 = end - 3;
  while (i < end4) {
    c ^= bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
    c = CRC_T3[c & 0xff] ^ CRC_T2[(c >>> 8) & 0xff] ^ CRC_T1[(c >>> 16) & 0xff] ^ CRC_T0[(c >>> 24) & 0xff];
    i += 4;
  }
  while (i < end) {
    c = CRC_T0[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    i++;
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function adler32(bytes) {
  let a = 1;
  let b = 0;
  const len = bytes.length;
  let i = 0;
  while (i < len) {
    const end = i + 5552 < len ? i + 5552 : len;
    const end4 = end - 3;
    while (i < end4) {
      a += bytes[i]; b += a;
      a += bytes[i + 1]; b += a;
      a += bytes[i + 2]; b += a;
      a += bytes[i + 3]; b += a;
      i += 4;
    }
    while (i < end) {
      a += bytes[i++];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

export function paeth(a, b, c) {
  const p = a + b - c;
  const pa = p >= a ? p - a : a - p;
  const pb = p >= b ? p - b : b - p;
  const pc = p >= c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export function decodePng(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let width = 0;
  let height = 0;
  let colourType = 0;
  let palette = null;
  let trns = null;
  const idat = [];
  while (at < bytes.length) {
    const len = view.getUint32(at);
    const t0 = bytes[at + 4], t1 = bytes[at + 5], t2 = bytes[at + 6], t3 = bytes[at + 7];
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (t0 === 73 && t1 === 72 && t2 === 68 && t3 === 82) { // IHDR
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0);
      height = dv.getUint32(4);
      colourType = data[9];
    } else if (t0 === 80 && t1 === 76 && t2 === 84 && t3 === 69) { // PLTE
      palette = data;
    } else if (t0 === 116 && t1 === 82 && t2 === 78 && t3 === 83) { // tRNS
      trns = data;
    } else if (t0 === 73 && t1 === 68 && t2 === 65 && t3 === 84) { // IDAT
      idat.push(data);
    } else if (t0 === 73 && t1 === 69 && t2 === 78 && t3 === 68) { // IEND
      break;
    }
  }
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const src = y * (stride + 1) + 1;
    const ft = raw[src - 1];
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < bpp; i++) samples[o + i] = raw[src + i];
      for (let i = bpp; i < stride; i++) samples[o + i] = raw[src + i] + samples[o + i - bpp];
    } else if (ft === 2) {
      if (y === 0) samples.set(raw.subarray(src, src + stride), o);
      else for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + samples[p + i];
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        samples[o + i] = raw[src + i] + ((a + b) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  if (colourType === 6) return { width, height, rgba: samples };
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      const r = samples[s], g = samples[s + 1], b = samples[s + 2];
      rgba[d] = r; rgba[d + 1] = g; rgba[d + 2] = b;
      rgba[d + 3] = ((r << 16) | (g << 8) | b) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const o = samples[i] * 4;
      rgba[d] = lut[o]; rgba[d + 1] = lut[o + 1]; rgba[d + 2] = lut[o + 2]; rgba[d + 3] = lut[o + 3];
    }
  }
  return { width, height, rgba };
}

export function encodePng(width, height, colourType, plte, trns, idat) {
  const ihdr = new Uint8Array(13);
  const idv = new DataView(ihdr.buffer);
  idv.setUint32(0, width);
  idv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = colourType;

  const chunks = [['IHDR', ihdr]];
  if (plte !== null) chunks.push(['PLTE', plte]);
  if (trns !== null) chunks.push(['tRNS', trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);

  let size = 8;
  for (let i = 0; i < chunks.length; i++) size += 12 + chunks[i][1].length;
  const out = new Uint8Array(size);
  const dv = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = 8;
  for (let i = 0; i < chunks.length; i++) {
    const type = chunks[i][0];
    const data = chunks[i][1];
    dv.setUint32(at, data.length);
    out[at + 4] = type.charCodeAt(0);
    out[at + 5] = type.charCodeAt(1);
    out[at + 6] = type.charCodeAt(2);
    out[at + 7] = type.charCodeAt(3);
    out.set(data, at + 8);
    dv.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}
