import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodePng, encodePng } from './png.mjs';
import { buildCandidateForms } from './color.mjs';
import { quickScreenForm, refineFiltersForForm } from './filter.mjs';
import { optimalDeflateZlib } from './deflate.mjs';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function squeezeImage(rgba, width, height) {
  const forms = buildCandidateForms(rgba, width, height);

  // Level-6 screening across candidate colour forms.
  const screened = forms.map((form) => quickScreenForm(form, width, height));
  screened.sort((a, b) => a.quickTotal - b.quickTotal);

  const top = screened[0];
  const ref = refineFiltersForForm(top, width, height);

  // Deterministic work budget scaled strictly by raw size & estimated compressed complexity (NEVER wall clock!).
  // Backed by our WASM findMatches + runDp engine (~2.5x faster!), allowing deeper chains and more iterations safely.
  const est = ref.estSize;
  const bpp = top.form.bpp;
  let iterations;
  let maxBlocks;
  let maxChain;
  let denseLimit;
  let exactLastPass;
  let denseDP;
  // Round 4: dense DP (all iterations exact-length) + halved iterations on
  // est <= 130k (dense DP converges in fewer passes), long chains only where
  // est <= 70k (they help small rich/alpha, hurt large grey/rich).
  if (est <= 25000 && bpp === 1) {
    iterations = 24;
    maxBlocks = 22;
    maxChain = 2048;
    denseLimit = 24;
    exactLastPass = true;
    denseDP = true;
  } else if (est <= 40000) {
    iterations = 20;
    maxBlocks = 22;
    maxChain = 2048;
    denseLimit = 20;
    exactLastPass = true;
    denseDP = true;
  } else if (est <= 130000) {
    iterations = bpp === 1 ? 48 : 20;
    maxBlocks = 22;
    maxChain = est <= 70000 ? 2048 : (bpp === 4 ? 1024 : 768);
    denseLimit = 20;
    exactLastPass = true;
    denseDP = true;
  } else if (est <= 260000) {
    iterations = 32;
    maxBlocks = 20;
    maxChain = bpp === 4 ? 1024 : 512;
    denseLimit = 16;
    exactLastPass = true;
    denseDP = false;
  } else {
    iterations = 16;
    maxBlocks = 16;
    maxChain = 192;
    denseLimit = 8;
    exactLastPass = true;
    denseDP = false;
  }

  const rowLen = width * top.form.bpp + 1;
  const f0Pal = (top.form.colourType === 3 && ref.allZeroFilter)
    ? { plte: top.form.plte, trns: top.form.trns }
    : null;

  const res = optimalDeflateZlib(ref.raw, {
    bpp: top.form.bpp,
    rowLen,
    iterations,
    maxBlocks,
    maxChain,
    denseLimit,
    exactLastPass,
    filter0Palette: f0Pal,
    denseDP,
  });

  const bestIdat = f0Pal !== null ? res.idat : res;
  const bestPlte = f0Pal !== null ? res.plte : top.form.plte;
  const bestTrns = f0Pal !== null ? res.trns : top.form.trns;

  return encodePng(width, height, top.form.colourType, bestPlte, bestTrns, bestIdat);
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const bytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodePng(bytes);
  const out = squeezeImage(rgba, width, height);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), out);
}
