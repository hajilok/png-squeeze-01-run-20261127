// Pure-JS WebAssembly optimal-DEFLATE accelerator (zero external dependencies, 100% deterministic).
// Compiles two native kernels sharing one linear WebAssembly.Memory:
//   1. findMatches: zero-sublen direct Pareto match finder with 4-byte i32.load match extension
//      and O(1) skipped cores inside >520-byte period-1 / period-bpp runs.
//   2. runDp: Int32 fixed-point optimal LZ77 DP with exact O(1) 0x8000|K Pareto-frontier 258-jump
//      and precomputed distance-symbol lookup.

function lebU(v) {
  const out = [];
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function lebS(v) {
  const out = [];
  let more = true;
  while (more) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function sec(id, body) {
  return [id, ...lebU(body.length), ...body];
}

function vec(items) {
  const out = lebU(items.length);
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    for (let j = 0; j < it.length; j++) out.push(it[j]);
  }
  return out;
}

function encStr(s) {
  const out = lebU(s.length);
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

// WASM opcodes
const BLOCK = 0x02, LOOP = 0x03, IF = 0x04, ELSE = 0x05, END = 0x0b, BR = 0x0c, BR_IF = 0x0d, RETURN = 0x0f, CALL = 0x10;
const LGET = 0x20, LSET = 0x21, LTEE = 0x22;
const I32_LOAD = 0x28, I32_LOAD8_U = 0x2d, I32_LOAD16_U = 0x2f;
const I32_STORE = 0x36, I32_STORE8 = 0x3a, I32_STORE16 = 0x3b;
const I32_CONST = 0x41;
const EQZ = 0x45, EQ = 0x46, NE = 0x47, LT_S = 0x48, GT_S = 0x4a, LE_S = 0x4c, GE_S = 0x4e;
const ADD = 0x6a, SUB = 0x6b, MUL = 0x6c, DIV_S = 0x6d, AND = 0x71, OR = 0x72, XOR = 0x73, SHL = 0x74, SHR_U = 0x76;
const I32 = 0x7f, VOID = 0x40;

const c32 = (n) => [I32_CONST, ...lebS(n)];
const ld32 = (off = 0, align = 2) => [I32_LOAD, align, ...lebU(off)];
const ld32u = (off = 0) => [I32_LOAD, 0, ...lebU(off)];
const ld16 = (off = 0) => [I32_LOAD16_U, 1, ...lebU(off)];
const ld8 = (off = 0) => [I32_LOAD8_U, 0, ...lebU(off)];
const st32 = (off = 0) => [I32_STORE, 2, ...lebU(off)];
const st16 = (off = 0) => [I32_STORE16, 1, ...lebU(off)];
const st8 = (off = 0) => [I32_STORE8, 0, ...lebU(off)];
const lg = (i) => [LGET, ...lebU(i)];
const ls = (i) => [LSET, ...lebU(i)];
const lt = (i) => [LTEE, ...lebU(i)];

// Scratch layout inside pWork (660 KB):
//   0      : mfHead   (i32[65536] = 262144B)
//   262144 : mfPrev   (i32[32768] = 131072B)
//   393216 : mfHead2  (i32[32768] = 131072B)
//   524288 : mfPrev2  (i32[32768] = 131072B)
//   655360 : parL     (u16[260]   = 520B)
//   655880 : parD     (u16[260]   = 520B)
//   656400 : distSymLo (u8[257]   = 257B)
//   656660 : distSymHi (u8[256]   = 256B)
//   656920 : llCostI        (i32[286] = 1144B)
//   658064 : lenTotalCostI  (i32[259] = 1036B)
//   659100 : dSymTotalCostI (i32[30]  = 120B)
//   659220 : sparseLens     (i32[17]  = 68B)
//   659288 : fastSparse     (i32[8]   = 32B)
// Total work area = 660480 bytes (aligned).
export const WORK_BYTES = 660480;
export const OFF_DIST_SYM_LO = 656400;
export const OFF_DIST_SYM_HI = 656660;
export const OFF_LL_COST = 656920;
export const OFF_LEN_COST = 658064;
export const OFF_DSYM_COST = 659100;
export const OFF_SPARSE_LENS = 659220;
export const OFF_FAST_SPARSE = 659288;

const OFF_MF_HEAD = 0;
const OFF_MF_PREV = 262144;
const OFF_MF_HEAD2 = 393216;
const OFF_MF_PREV2 = 524288;
const OFF_PAR_L = 655360;
const OFF_PAR_D = 655880;
const WSIZE = 32768;
const WMASK = 32767;
const HMASK = 65535;
const H2MASK = 32767;
const INF = 0x70000000;

function emitWasmModule() {
  // ---- Function 0: insertPareto(pWork, cnt, l, d) -> newCnt
  const fnInsertPareto = () => {
    const pW = 0, cnt = 1, l = 2, d = 3;
    const k = 4, j = 5, tail = 6, t = 7, last = 8;
    const parLAt = (idx) => [...lg(pW), ...idx, ...c32(1), SHL, ADD];
    const parDAt = (idx) => [...lg(pW), ...idx, ...c32(1), SHL, ADD];
    const body = [
      // if (cnt === 0) { parL[0]=l; parD[0]=d; return 1; }
      ...lg(cnt), EQZ, IF, VOID,
        ...lg(pW), ...lg(l), ...st16(OFF_PAR_L),
        ...lg(pW), ...lg(d), ...st16(OFF_PAR_D),
        ...c32(1), RETURN,
      END,
      ...lg(cnt), ...c32(1), SUB, ...ls(last),
      // if (d >= parD[last])
      ...lg(d), ...parDAt(lg(last)), ...ld16(OFF_PAR_D), GE_S, IF, VOID,
        ...lg(l), ...parLAt(lg(last)), ...ld16(OFF_PAR_L), LE_S, IF, VOID,
          ...lg(cnt), RETURN,
        END,
        ...lg(d), ...parDAt(lg(last)), ...ld16(OFF_PAR_D), EQ, IF, VOID,
          ...parLAt(lg(last)), ...lg(l), ...st16(OFF_PAR_L),
          ...lg(cnt), RETURN,
        END,
        ...parLAt(lg(cnt)), ...lg(l), ...st16(OFF_PAR_L),
        ...parDAt(lg(cnt)), ...lg(d), ...st16(OFF_PAR_D),
        ...lg(cnt), ...c32(1), ADD, RETURN,
      END,
      // while (k < cnt && parD[k] < d) k++
      ...c32(0), ...ls(k),
      BLOCK, VOID,
        LOOP, VOID,
          ...lg(k), ...lg(cnt), GE_S, BR_IF, 1,
          ...parDAt(lg(k)), ...ld16(OFF_PAR_D), ...lg(d), GE_S, BR_IF, 1,
          ...lg(k), ...c32(1), ADD, ...ls(k),
          BR, 0,
        END,
      END,
      // if (k > 0 && parL[k - 1] >= l) return cnt
      ...lg(k), ...c32(0), GT_S, IF, VOID,
        ...parLAt([...lg(k), ...c32(1), SUB]), ...ld16(OFF_PAR_L), ...lg(l), GE_S, IF, VOID,
          ...lg(cnt), RETURN,
        END,
      END,
      // j = k; while (j < cnt && parL[j] <= l) j++
      ...lg(k), ...ls(j),
      BLOCK, VOID,
        LOOP, VOID,
          ...lg(j), ...lg(cnt), GE_S, BR_IF, 1,
          ...parLAt(lg(j)), ...ld16(OFF_PAR_L), ...lg(l), GT_S, BR_IF, 1,
          ...lg(j), ...c32(1), ADD, ...ls(j),
          BR, 0,
        END,
      END,
      ...lg(cnt), ...lg(j), SUB, ...ls(tail),
      // if (j === k) shift right
      ...lg(j), ...lg(k), EQ, IF, VOID,
        ...lg(cnt), ...c32(1), SUB, ...ls(t),
        ...lg(t), ...lg(k), GE_S, IF, VOID,
          LOOP, VOID,
            ...parLAt([...lg(t), ...c32(1), ADD]), ...parLAt(lg(t)), ...ld16(OFF_PAR_L), ...st16(OFF_PAR_L),
            ...parDAt([...lg(t), ...c32(1), ADD]), ...parDAt(lg(t)), ...ld16(OFF_PAR_D), ...st16(OFF_PAR_D),
            ...lg(t), ...c32(1), SUB, ...lt(t), ...lg(k), GE_S, BR_IF, 0,
          END,
        END,
      ELSE,
        // else if (j > k + 1) shift left
        ...lg(j), ...lg(k), ...c32(1), ADD, GT_S, IF, VOID,
          ...c32(0), ...ls(t),
          ...lg(t), ...lg(tail), LT_S, IF, VOID,
            LOOP, VOID,
              ...parLAt([...lg(k), ...c32(1), ADD, ...lg(t), ADD]),
              ...parLAt([...lg(j), ...lg(t), ADD]), ...ld16(OFF_PAR_L), ...st16(OFF_PAR_L),
              ...parDAt([...lg(k), ...c32(1), ADD, ...lg(t), ADD]),
              ...parDAt([...lg(j), ...lg(t), ADD]), ...ld16(OFF_PAR_D), ...st16(OFF_PAR_D),
              ...lg(t), ...c32(1), ADD, ...lt(t), ...lg(tail), LT_S, BR_IF, 0,
            END,
          END,
        END,
      END,
      ...parLAt(lg(k)), ...lg(l), ...st16(OFF_PAR_L),
      ...parDAt(lg(k)), ...lg(d), ...st16(OFF_PAR_D),
      ...lg(k), ...c32(1), ADD, ...lg(tail), ADD,
      END,
    ];
    return [...vec([[5, I32]]), ...body];
  };

  // ---- Function 1: insertPos(p, dataLen, winStart, bpp, hasSameP, pData, pSame1, pSameP, pWork) -> ()
  const fnInsertPos = () => {
    const p = 0, dataLen = 1, winStart = 2, bpp = 3, hasSameP = 4;
    const pData = 5, pSame1 = 6, pSameP = 7, pW = 8;
    const s1 = 9, b0 = 10, b1 = 11, b2 = 12, h = 13, slot = 14;
    const body = [
      // if (p + 2 >= dataLen) return
      ...lg(p), ...c32(2), ADD, ...lg(dataLen), GE_S, IF, VOID, RETURN, END,
      ...lg(pSame1), ...lg(p), ...c32(1), SHL, ADD, ...ld16(0), ...ls(s1),
      ...lg(pData), ...lg(p), ADD, ...ld8(0), ...ls(b0),
      ...lg(p), ...c32(WMASK), AND, ...c32(2), SHL, ...ls(slot),
      // if (s1 >= 3 && s1 <= 258) insert into mfHead2
      ...lg(s1), ...c32(3), GE_S, IF, VOID,
        ...lg(s1), ...c32(258), LE_S, IF, VOID,
          ...lg(b0), ...c32(7), SHL, ...lg(s1), XOR, ...c32(H2MASK), AND, ...c32(2), SHL, ...ls(h),
          ...lg(pW), ...lg(slot), ADD,
          ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD2), ...st32(OFF_MF_PREV2),
          ...lg(pW), ...lg(h), ADD, ...lg(p), ...st32(OFF_MF_HEAD2),
        END,
      END,
      // if (s1 >= 4 && p > winStart && data[p - 1] === b0) return
      ...lg(s1), ...c32(4), GE_S, IF, VOID,
        ...lg(p), ...lg(winStart), GT_S, IF, VOID,
          ...lg(pData), ...lg(p), ADD, ...c32(1), SUB, ...ld8(0), ...lg(b0), EQ, IF, VOID, RETURN, END,
        END,
      END,
      // if (hasSameP && p >= bpp + winStart && sameP[p - bpp] > 260 && sameP[p] > 260) return
      ...lg(hasSameP), IF, VOID,
        ...lg(p), ...lg(bpp), ...lg(winStart), ADD, GE_S, IF, VOID,
          ...lg(pSameP), ...lg(p), ...lg(bpp), SUB, ...c32(1), SHL, ADD, ...ld16(0), ...c32(260), GT_S, IF, VOID,
            ...lg(pSameP), ...lg(p), ...c32(1), SHL, ADD, ...ld16(0), ...c32(260), GT_S, IF, VOID, RETURN, END,
          END,
        END,
      END,
      // h = (((b0 << 10) ^ (b1 << 5) ^ b2) + (b0 << 1) + (b2 << 8)) & HMASK
      ...lg(pData), ...lg(p), ADD, ...ld8(1), ...ls(b1),
      ...lg(pData), ...lg(p), ADD, ...ld8(2), ...ls(b2),
      ...lg(b0), ...c32(10), SHL,
      ...lg(b1), ...c32(5), SHL, XOR,
      ...lg(b2), XOR,
      ...lg(b0), ...c32(1), SHL, ADD,
      ...lg(b2), ...c32(8), SHL, ADD,
      ...c32(HMASK), AND, ...c32(2), SHL, ...ls(h),
      ...lg(pW), ...lg(slot), ADD,
      ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD), ...st32(OFF_MF_PREV),
      ...lg(pW), ...lg(h), ADD, ...lg(p), ...st32(OFF_MF_HEAD),
      END,
    ];
    return [...vec([[6, I32]]), ...body];
  };

  // ---- Function 2: findMatches(
  //   0:B, 1:blockStart, 2:dataLen, 3:bpp, 4:rowLen, 5:maxChain, 6:hasSameP, 7:hasSameRow, 8:maxMTop,
  //   9:pData, 10:pSame1, 11:pSameP, 12:pSameRow, 13:pWork, 14:pMOff, 15:pMLen, 16:pMDist, 17:pMDistSym
  // ) -> mTop (or -1 if capacity exceeded)
  const fnFindMatches = () => {
    const B = 0, blockStart = 1, dataLen = 2, bpp = 3, rowLen = 4, maxChain = 5;
    const hasSameP = 6, hasSameRow = 7, maxMTop = 8;
    const pData = 9, pSame1 = 10, pSameP = 11, pSameRow = 12, pW = 13;
    const pMOff = 14, pMLen = 15, pMDist = 16, pMDistSym = 17;

    // Locals 18..47 (30 locals)
    const mTop = 18, winStart = 19, i = 20, pos = 21, rem = 22, maxL = 23, s1 = 24, b0 = 25, minP = 26;
    const span = 27, K = 28, jumpSpan = 29, j = 30, pCnt = 31, bestL = 32, h = 33, cur = 34, chain = 35;
    const b1 = 36, b2 = 37, l = 38, d = 39, nxt = 40, endByte = 41, endByteM1 = 42, sr = 43, r1 = 44, sp = 45, tmp = 46, closeMin = 47;

    const callInsertPos = (posExpr) => [
      ...posExpr, ...lg(dataLen), ...lg(winStart), ...lg(bpp), ...lg(hasSameP),
      ...lg(pData), ...lg(pSame1), ...lg(pSameP), ...lg(pW), CALL, 1,
    ];

    const pushDistSym = (dExpr) => [
      ...dExpr, ...lt(tmp), ...c32(256), LE_S, IF, I32,
        ...lg(pW), ...lg(tmp), ADD, ...ld8(OFF_DIST_SYM_LO),
      ELSE,
        ...lg(pW), ...lg(tmp), ...c32(1), SUB, ...c32(7), SHR_U, ADD, ...ld8(OFF_DIST_SYM_HI),
      END,
    ];

    // Emit single match (lenExpr, distExpr) into mLen/mDist/mDistSym
    const emitSingle = (lenExpr, distExpr) => [
      ...lg(mTop), ...c32(1), ADD, ...lg(maxMTop), GT_S, IF, VOID, ...c32(-1), RETURN, END,
      ...lg(pMLen), ...lg(mTop), ...c32(1), SHL, ADD, ...lenExpr, ...st16(0),
      ...lg(pMDist), ...lg(mTop), ...c32(1), SHL, ADD, ...distExpr, ...st16(0),
      ...lg(pMDistSym), ...lg(mTop), ADD, ...pushDistSym(distExpr), ...st8(0),
      ...lg(mTop), ...c32(1), ADD, ...ls(mTop),
    ];

    // Flush pCnt entries from parL/parD into mLen/mDist/mDistSym
    const flushPareto = () => [
      ...lg(pCnt), ...c32(0), GT_S, IF, VOID,
        ...lg(mTop), ...lg(pCnt), ADD, ...lg(maxMTop), GT_S, IF, VOID, ...c32(-1), RETURN, END,
        ...c32(0), ...ls(j),
        LOOP, VOID,
          ...lg(pMLen), ...lg(mTop), ...c32(1), SHL, ADD,
          ...lg(pW), ...lg(j), ...c32(1), SHL, ADD, ...ld16(OFF_PAR_L), ...st16(0),
          ...lg(pW), ...lg(j), ...c32(1), SHL, ADD, ...ld16(OFF_PAR_D), ...ls(d),
          ...lg(pMDist), ...lg(mTop), ...c32(1), SHL, ADD, ...lg(d), ...st16(0),
          ...lg(pMDistSym), ...lg(mTop), ADD, ...pushDistSym(lg(d)), ...st8(0),
          ...lg(mTop), ...c32(1), ADD, ...ls(mTop),
          ...lg(j), ...c32(1), ADD, ...lt(j), ...lg(pCnt), LT_S, BR_IF, 0,
        END,
      END,
    ];

    // Extend match length starting at l between cur and pos up to maxL using 4-byte i32.load then byte tail!
    const extendMatch = () => [
      BLOCK, VOID,
        LOOP, VOID,
          ...lg(l), ...c32(4), ADD, ...lg(maxL), GT_S, BR_IF, 1,
          ...lg(pData), ...lg(cur), ...lg(l), ADD, ADD, ...ld32u(0),
          ...lg(pData), ...lg(pos), ...lg(l), ADD, ADD, ...ld32u(0),
          NE, BR_IF, 1,
          ...lg(l), ...c32(4), ADD, ...ls(l),
          BR, 0,
        END,
      END,
      BLOCK, VOID,
        LOOP, VOID,
          ...lg(l), ...lg(maxL), GE_S, BR_IF, 1,
          ...lg(pData), ...lg(cur), ...lg(l), ADD, ADD, ...ld8(0),
          ...lg(pData), ...lg(pos), ...lg(l), ADD, ADD, ...ld8(0),
          NE, BR_IF, 1,
          ...lg(l), ...c32(1), ADD, ...ls(l),
          BR, 0,
        END,
      END,
    ];

    const body = [
      // Fill mfHead, mfPrev, mfHead2, mfPrev2 with -1 (163840 i32s = 655360B)
      ...c32(0), ...ls(i),
      LOOP, VOID,
        ...lg(pW), ...lg(i), ADD, ...c32(-1), ...st32(0),
        ...lg(i), ...c32(4), ADD, ...lt(i), ...c32(655360), LT_S, BR_IF, 0,
      END,

      // winStart = max(0, blockStart - WSIZE)
      ...lg(blockStart), ...c32(WSIZE), SUB, ...lt(winStart), ...c32(0), LT_S, IF, VOID, ...c32(0), ...ls(winStart), END,

      // Preload dictionary window [winStart .. blockStart)
      ...lg(winStart), ...ls(i),
      ...lg(i), ...lg(blockStart), LT_S, IF, VOID,
        LOOP, VOID,
          ...callInsertPos(lg(i)),
          ...lg(i), ...c32(1), ADD, ...lt(i), ...lg(blockStart), LT_S, BR_IF, 0,
        END,
      END,

      // Main loop: for (i = 0; i < B; i++)
      ...c32(0), ...ls(mTop),
      ...c32(0), ...ls(i),
      BLOCK, VOID, // exit loop
        LOOP, VOID,
          ...lg(i), ...lg(B), GE_S, BR_IF, 1,

          BLOCK, VOID, // continue-body
            // mOff[i] = mTop
            ...lg(pMOff), ...lg(i), ...c32(2), SHL, ADD, ...lg(mTop), ...st32(0),
            ...lg(blockStart), ...lg(i), ADD, ...ls(pos),
            ...lg(B), ...lg(i), SUB, ...ls(rem),
            ...lg(rem), ...c32(3), LT_S, IF, VOID,
              ...callInsertPos(lg(pos)),
              BR, 1,
            END,
            ...lg(rem), ...c32(258), LT_S, IF, I32, ...lg(rem), ELSE, ...c32(258), END, ...ls(maxL),
            ...lg(pSame1), ...lg(pos), ...c32(1), SHL, ADD, ...ld16(0), ...ls(s1),
            ...lg(pData), ...lg(pos), ADD, ...ld8(0), ...ls(b0),
            ...lg(pos), ...c32(WSIZE), GT_S, IF, I32, ...lg(pos), ...c32(WSIZE), SUB, ELSE, ...c32(0), END, ...ls(minP),

            // ---- FAST PATH 1: inside period-1 run
            ...lg(s1), ...c32(3), GE_S, IF, VOID,
              ...lg(pos), ...lg(minP), GT_S, IF, VOID,
                ...lg(pData), ...lg(pos), ADD, ...c32(1), SUB, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                  // Skip >520-byte run core
                  ...lg(i), ...c32(0), GT_S, IF, VOID,
                    ...lg(s1), ...c32(520), GE_S, IF, VOID,
                      ...lg(rem), ...c32(520), GE_S, IF, VOID,
                        ...lg(s1), ...lg(rem), LT_S, IF, I32, ...lg(s1), ELSE, ...lg(rem), END, ...ls(span),
                        ...lg(span), ...c32(260), SUB, ...c32(258), DIV_S, ...lt(K),
                        ...c32(1), GE_S, IF, VOID,
                          ...lg(K), ...c32(258), MUL, ...ls(jumpSpan),
                          ...c32(0), ...ls(j),
                          LOOP, VOID,
                            ...lg(pMOff), ...lg(i), ...lg(j), ADD, ...c32(2), SHL, ADD, ...lg(mTop), ...st32(0),
                            ...lg(j), ...c32(1), ADD, ...lt(j), ...lg(jumpSpan), LT_S, BR_IF, 0,
                          END,
                          ...lg(i), ...lg(jumpSpan), ADD, ...c32(1), SUB, ...ls(i),
                          BR, 7, // continue-body
                        END,
                      END,
                    END,
                  END,

                  ...lg(s1), ...lg(maxL), LT_S, IF, I32, ...lg(s1), ELSE, ...lg(maxL), END, ...ls(r1),
                  ...lg(r1), ...lg(maxL), EQ, IF, VOID,
                    ...emitSingle(lg(maxL), c32(1)),
                    ...lg(s1), ...c32(258), LE_S, IF, VOID, ...callInsertPos(lg(pos)), END,
                    BR, 4, // continue-body
                  END,

                  // Run-crossing via mfHead2
                  ...lg(pW), ...lg(r1), ...st16(OFF_PAR_L),
                  ...lg(pW), ...c32(1), ...st16(OFF_PAR_D),
                  ...c32(1), ...ls(pCnt),
                  ...lg(r1), ...ls(bestL),

                  ...lg(b0), ...c32(7), SHL, ...lg(r1), XOR, ...c32(H2MASK), AND, ...c32(2), SHL, ...ls(h),
                  ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD2), ...ls(cur),
                  ...lg(r1), ...c32(6), LE_S, IF, I32, ...c32(96), ELSE, ...c32(48), END, ...ls(chain),
                  ...lg(pData), ...lg(pos), ...lg(r1), ADD, ADD, ...ld8(0), ...ls(endByte),
                  BLOCK, VOID,
                    LOOP, VOID,
                      ...lg(cur), ...lg(minP), LT_S, BR_IF, 1,
                      ...lg(chain), ...c32(0), LE_S, BR_IF, 1,
                      ...lg(chain), ...c32(1), SUB, ...ls(chain),
                      ...lg(pSame1), ...lg(cur), ...c32(1), SHL, ADD, ...ld16(0), ...lg(r1), EQ, IF, VOID,
                        ...lg(pData), ...lg(cur), ADD, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                          ...lg(pData), ...lg(cur), ...lg(r1), ADD, ADD, ...ld8(0), ...lg(endByte), EQ, IF, VOID,
                            ...lg(r1), ...c32(1), ADD, ...ls(l),
                            ...extendMatch(),
                            ...lg(l), ...lg(bestL), GT_S, IF, VOID,
                              ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(l), ...st16(OFF_PAR_L),
                              ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(pos), ...lg(cur), SUB, ...st16(OFF_PAR_D),
                              ...lg(pCnt), ...c32(1), ADD, ...ls(pCnt),
                              ...lg(l), ...ls(bestL),
                              ...lg(bestL), ...lg(maxL), EQ, BR_IF, 5,
                            END,
                          END,
                        END,
                      END,
                      ...lg(pW), ...lg(cur), ...c32(WMASK), AND, ...c32(2), SHL, ADD, ...ld32(OFF_MF_PREV2), ...ls(nxt),
                      ...lg(nxt), ...lg(cur), GE_S, BR_IF, 1,
                      ...lg(nxt), ...ls(cur),
                      BR, 0,
                    END,
                  END,

                  ...lg(bestL), ...lg(maxL), LT_S, IF, VOID,
                    ...lg(hasSameRow), IF, VOID,
                      ...lg(pSameRow), ...lg(pos), ...c32(1), SHL, ADD, ...ld16(0), ...lt(sr),
                      ...lg(maxL), GT_S, IF, VOID, ...lg(maxL), ...ls(sr), END,
                      ...lg(sr), ...lg(bestL), GT_S, IF, VOID,
                        ...lg(pW), ...lg(pCnt), ...lg(sr), ...lg(rowLen), CALL, 0, ...ls(pCnt),
                        ...lg(sr), ...ls(bestL),
                      END,
                    END,
                  END,

                  ...flushPareto(),
                  ...callInsertPos(lg(pos)),
                  BR, 3, // continue-body
                END,
              END,
            END,

            // ---- FAST PATH 2: inside period-bpp solid color span
            ...lg(hasSameP), IF, VOID,
              ...lg(pos), ...lg(bpp), ...lg(minP), ADD, GE_S, IF, VOID,
                ...lg(pSameP), ...lg(pos), ...lg(bpp), SUB, ...c32(1), SHL, ADD, ...ld16(0), ...lt(sp),
                ...lg(maxL), GE_S, IF, VOID,
                  ...lg(i), ...lg(bpp), GE_S, IF, VOID,
                    ...lg(sp), ...c32(528), GE_S, IF, VOID,
                      ...lg(rem), ...c32(528), GE_S, IF, VOID,
                        ...lg(sp), ...lg(rem), LT_S, IF, I32, ...lg(sp), ELSE, ...lg(rem), END, ...ls(span),
                        ...lg(span), ...c32(268), SUB, ...c32(258), DIV_S, ...lt(K),
                        ...c32(1), GE_S, IF, VOID,
                          ...lg(K), ...c32(258), MUL, ...ls(jumpSpan),
                          ...c32(0), ...ls(j),
                          LOOP, VOID,
                            ...lg(pMOff), ...lg(i), ...lg(j), ADD, ...c32(2), SHL, ADD, ...lg(mTop), ...st32(0),
                            ...lg(j), ...c32(1), ADD, ...lt(j), ...lg(jumpSpan), LT_S, BR_IF, 0,
                          END,
                          ...lg(i), ...lg(jumpSpan), ADD, ...c32(1), SUB, ...ls(i),
                          BR, 7, // continue-body
                        END,
                      END,
                    END,
                  END,
                  ...emitSingle(lg(maxL), lg(bpp)),
                  ...lg(pSameP), ...lg(pos), ...c32(1), SHL, ADD, ...ld16(0), ...c32(260), LE_S, IF, VOID,
                    ...callInsertPos(lg(pos)),
                  END,
                  BR, 3, // continue-body
                END,
              END,
            END,

            // ---- FAST PATH 3: identical scanline span (sameRow[pos] >= maxL)
            ...c32(0), ...ls(sr),
            ...lg(hasSameRow), IF, VOID,
              ...lg(pSameRow), ...lg(pos), ...c32(1), SHL, ADD, ...ld16(0), ...lt(sr),
              ...lg(maxL), GT_S, IF, VOID, ...lg(maxL), ...ls(sr), END,
            END,
            ...lg(sr), ...lg(maxL), EQ, IF, VOID,
              ...lg(pos), ...lg(rowLen), SUB, ...lg(minP), GE_S, IF, VOID,
                ...c32(0), ...ls(pCnt),
                ...c32(2), ...ls(bestL),
                ...lg(hasSameP), IF, VOID,
                  ...lg(pos), ...lg(bpp), ...lg(minP), ADD, GE_S, IF, VOID,
                    ...lg(pSameP), ...lg(pos), ...lg(bpp), SUB, ...c32(1), SHL, ADD, ...ld16(0), ...lt(sp),
                    ...c32(3), GE_S, IF, VOID,
                      ...lg(sp), ...lg(maxL), LT_S, IF, I32, ...lg(sp), ELSE, ...lg(maxL), END, ...ls(bestL),
                      ...lg(pW), ...lg(bestL), ...st16(OFF_PAR_L),
                      ...lg(pW), ...lg(bpp), ...st16(OFF_PAR_D),
                      ...c32(1), ...ls(pCnt),
                    END,
                  END,
                END,
                ...lg(bestL), ...lg(maxL), LT_S, IF, VOID,
                  ...lg(pData), ...lg(pos), ADD, ...ld8(1), ...ls(b1),
                  ...lg(pData), ...lg(pos), ADD, ...ld8(2), ...ls(b2),
                  ...lg(b0), ...c32(10), SHL, ...lg(b1), ...c32(5), SHL, XOR, ...lg(b2), XOR,
                  ...lg(b0), ...c32(1), SHL, ADD, ...lg(b2), ...c32(8), SHL, ADD,
                  ...c32(HMASK), AND, ...c32(2), SHL, ...ls(h),
                  ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD), ...ls(cur),
                  ...lg(pos), ...lg(rowLen), SUB, ...c32(1), ADD, ...lt(closeMin),
                  ...lg(minP), LT_S, IF, VOID, ...lg(minP), ...ls(closeMin), END,
                  ...c32(4), ...ls(chain),
                  ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ADD, ...ld8(0), ...ls(endByte),
                  BLOCK, VOID,
                    LOOP, VOID,
                      ...lg(cur), ...lg(closeMin), LT_S, BR_IF, 1,
                      ...lg(chain), ...c32(0), LE_S, BR_IF, 1,
                      ...lg(chain), ...c32(1), SUB, ...ls(chain),
                      ...lg(pData), ...lg(cur), ...lg(bestL), ADD, ADD, ...ld8(0), ...lg(endByte), EQ, IF, VOID,
                        ...lg(pData), ...lg(cur), ADD, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                          ...lg(pData), ...lg(cur), ADD, ...ld8(1), ...lg(b1), EQ, IF, VOID,
                            ...lg(pData), ...lg(cur), ADD, ...ld8(2), ...lg(b2), EQ, IF, VOID,
                              ...c32(3), ...ls(l),
                              ...extendMatch(),
                              ...lg(l), ...lg(bestL), GT_S, IF, VOID,
                                ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(l), ...st16(OFF_PAR_L),
                                ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(pos), ...lg(cur), SUB, ...st16(OFF_PAR_D),
                                ...lg(pCnt), ...c32(1), ADD, ...ls(pCnt),
                                ...lg(l), ...ls(bestL),
                                ...lg(bestL), ...lg(maxL), EQ, BR_IF, 6,
                                ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ADD, ...ld8(0), ...ls(endByte),
                              END,
                            END,
                          END,
                        END,
                      END,
                      ...lg(pW), ...lg(cur), ...c32(WMASK), AND, ...c32(2), SHL, ADD, ...ld32(OFF_MF_PREV), ...ls(nxt),
                      ...lg(nxt), ...lg(cur), GE_S, BR_IF, 1,
                      ...lg(nxt), ...ls(cur),
                      BR, 0,
                    END,
                  END,
                  ...lg(bestL), ...lg(maxL), LT_S, IF, VOID,
                    ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(maxL), ...st16(OFF_PAR_L),
                    ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(rowLen), ...st16(OFF_PAR_D),
                    ...lg(pCnt), ...c32(1), ADD, ...ls(pCnt),
                  END,
                END,
                ...flushPareto(),
                ...callInsertPos(lg(pos)),
                BR, 2, // continue-body
              END,
            END,

            // ---- GENERAL PATH: full direct Pareto search with 4-byte i32.load extension!
            ...lg(pData), ...lg(pos), ADD, ...ld8(1), ...ls(b1),
            ...lg(pData), ...lg(pos), ADD, ...ld8(2), ...ls(b2),
            ...c32(0), ...ls(pCnt),
            ...c32(2), ...ls(bestL),

            ...lg(hasSameP), IF, VOID,
              ...lg(pos), ...lg(bpp), ...lg(minP), ADD, GE_S, IF, VOID,
                ...lg(pSameP), ...lg(pos), ...lg(bpp), SUB, ...c32(1), SHL, ADD, ...ld16(0), ...lt(sp),
                ...c32(3), GE_S, IF, VOID,
                  ...lg(sp), ...lg(maxL), LT_S, IF, I32, ...lg(sp), ELSE, ...lg(maxL), END, ...ls(bestL),
                  ...lg(pW), ...lg(bestL), ...st16(OFF_PAR_L),
                  ...lg(pW), ...lg(bpp), ...st16(OFF_PAR_D),
                  ...c32(1), ...ls(pCnt),
                END,
              END,
            END,

            ...lg(b0), ...c32(10), SHL, ...lg(b1), ...c32(5), SHL, XOR, ...lg(b2), XOR,
            ...lg(b0), ...c32(1), SHL, ADD, ...lg(b2), ...c32(8), SHL, ADD,
            ...c32(HMASK), AND, ...c32(2), SHL, ...ls(h),
            ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD), ...ls(cur),
            ...lg(maxChain), ...ls(chain),
            // Gentle chain reduction only for very long matches (>= 48) so short sameP never hides long UI matches!
            ...lg(bestL), ...c32(48), GE_S, IF, VOID,
              ...lg(chain), ...c32(64), GT_S, IF, VOID, ...c32(64), ...ls(chain), END,
            END,
            ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ADD, ...ld8(0), ...ls(endByte),
            ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ...c32(1), SUB, ADD, ...ld8(0), ...ls(endByteM1),

            BLOCK, VOID,
              LOOP, VOID,
                ...lg(cur), ...lg(minP), LT_S, BR_IF, 1,
                ...lg(chain), ...c32(0), LE_S, BR_IF, 1,
                ...lg(chain), ...c32(1), SUB, ...ls(chain),

                ...lg(pData), ...lg(cur), ...lg(bestL), ADD, ADD, ...ld8(0), ...lg(endByte), EQ, IF, VOID,
                  ...lg(pData), ...lg(cur), ...lg(bestL), ADD, ...c32(1), SUB, ADD, ...ld8(0), ...lg(endByteM1), EQ, IF, VOID,
                    ...lg(pData), ...lg(cur), ADD, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                      ...lg(pData), ...lg(cur), ADD, ...ld8(1), ...lg(b1), EQ, IF, VOID,
                        ...lg(pData), ...lg(cur), ADD, ...ld8(2), ...lg(b2), EQ, IF, VOID,
                          ...c32(3), ...ls(l),
                          ...lg(s1), ...c32(3), GE_S, IF, VOID,
                            ...lg(pSame1), ...lg(cur), ...c32(1), SHL, ADD, ...ld16(0), ...lt(r1),
                            ...c32(3), GE_S, IF, VOID,
                              ...lg(s1), ...lg(r1), LT_S, IF, I32, ...lg(s1), ELSE, ...lg(r1), END, ...lt(r1),
                              ...lg(maxL), LT_S, IF, I32, ...lg(r1), ELSE, ...lg(maxL), END, ...ls(l),
                            END,
                          END,
                          ...extendMatch(),
                          ...lg(l), ...lg(bestL), GT_S, IF, VOID,
                            ...lg(pos), ...lg(cur), SUB, ...ls(d),
                            // Fast append when d > parD[pCnt-1], else insertPareto
                            ...lg(pCnt), ...c32(0), GT_S, IF, I32,
                              ...lg(d), ...lg(pW), ...lg(pCnt), ...c32(1), SUB, ...c32(1), SHL, ADD, ...ld16(OFF_PAR_D), LE_S,
                            ELSE, ...c32(0), END,
                            IF, VOID,
                              ...lg(pW), ...lg(pCnt), ...lg(l), ...lg(d), CALL, 0, ...ls(pCnt),
                            ELSE,
                              ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(l), ...st16(OFF_PAR_L),
                              ...lg(pW), ...lg(pCnt), ...c32(1), SHL, ADD, ...lg(d), ...st16(OFF_PAR_D),
                              ...lg(pCnt), ...c32(1), ADD, ...ls(pCnt),
                            END,
                            ...lg(l), ...ls(bestL),
                            ...lg(bestL), ...lg(maxL), EQ, BR_IF, 7,
                            ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ADD, ...ld8(0), ...ls(endByte),
                            ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ...c32(1), SUB, ADD, ...ld8(0), ...ls(endByteM1),
                            ...lg(bestL), ...c32(48), GE_S, IF, VOID,
                              ...lg(chain), ...c32(48), GT_S, IF, VOID, ...c32(48), ...ls(chain), END,
                            ELSE,
                              ...lg(bestL), ...c32(16), GE_S, IF, VOID,
                                ...lg(chain), ...c32(128), GT_S, IF, VOID, ...c32(128), ...ls(chain), END,
                              END,
                            END,
                          END,
                        END,
                      END,
                    END,
                  END,
                END,

                ...lg(pW), ...lg(cur), ...c32(WMASK), AND, ...c32(2), SHL, ADD, ...ld32(OFF_MF_PREV), ...ls(nxt),
                ...lg(nxt), ...lg(cur), GE_S, BR_IF, 1,
                ...lg(nxt), ...ls(cur),
                BR, 0,
              END,
            END,

            // Vertical 1-row match
            ...lg(sr), ...c32(3), GE_S, IF, VOID,
              ...lg(pos), ...lg(rowLen), SUB, ...lg(minP), GE_S, IF, VOID,
                ...lg(pW), ...lg(pCnt), ...lg(sr), ...lg(rowLen), CALL, 0, ...ls(pCnt),
                ...lg(sr), ...lg(bestL), GT_S, IF, VOID, ...lg(sr), ...ls(bestL), END,
              END,
            END,

            // Vertical 2-row match
            ...lg(bestL), ...lg(maxL), LT_S, IF, VOID,
              ...lg(rowLen), ...c32(1), SHL, ...lt(d), ...c32(WSIZE), LE_S, IF, VOID,
                ...lg(pos), ...lg(d), SUB, ...lt(cur), ...lg(minP), GE_S, IF, VOID,
                  ...lg(pData), ...lg(cur), ...lg(bestL), ADD, ADD, ...ld8(0),
                  ...lg(pData), ...lg(pos), ...lg(bestL), ADD, ADD, ...ld8(0), EQ, IF, VOID,
                    ...lg(pData), ...lg(cur), ADD, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                      ...lg(pData), ...lg(cur), ADD, ...ld8(1), ...lg(b1), EQ, IF, VOID,
                        ...lg(pData), ...lg(cur), ADD, ...ld8(2), ...lg(b2), EQ, IF, VOID,
                          ...c32(3), ...ls(l),
                          ...extendMatch(),
                          ...lg(pW), ...lg(pCnt), ...lg(l), ...lg(d), CALL, 0, ...ls(pCnt),
                          ...lg(l), ...lg(bestL), GT_S, IF, VOID, ...lg(l), ...ls(bestL), END,
                        END,
                      END,
                    END,
                  END,
                END,
              END,
            END,

            // Run-start crossing via mfHead2
            ...lg(s1), ...c32(4), GE_S, IF, VOID,
              ...lg(s1), ...lg(maxL), LT_S, IF, VOID,
                ...lg(bestL), ...lg(maxL), LT_S, IF, VOID,
                  ...lg(b0), ...c32(7), SHL, ...lg(s1), XOR, ...c32(H2MASK), AND, ...c32(2), SHL, ...ls(h),
                  ...lg(pW), ...lg(h), ADD, ...ld32(OFF_MF_HEAD2), ...ls(cur),
                  ...c32(64), ...ls(chain),
                  ...lg(pData), ...lg(pos), ...lg(s1), ADD, ADD, ...ld8(0), ...ls(endByte),
                  BLOCK, VOID,
                    LOOP, VOID,
                      ...lg(cur), ...lg(minP), LT_S, BR_IF, 1,
                      ...lg(chain), ...c32(0), LE_S, BR_IF, 1,
                      ...lg(chain), ...c32(1), SUB, ...ls(chain),
                      ...lg(pSame1), ...lg(cur), ...c32(1), SHL, ADD, ...ld16(0), ...lg(s1), EQ, IF, VOID,
                        ...lg(pData), ...lg(cur), ADD, ...ld8(0), ...lg(b0), EQ, IF, VOID,
                          ...lg(pData), ...lg(cur), ...lg(s1), ADD, ADD, ...ld8(0), ...lg(endByte), EQ, IF, VOID,
                            ...lg(s1), ...c32(1), ADD, ...ls(l),
                            ...extendMatch(),
                            ...lg(pW), ...lg(pCnt), ...lg(l), ...lg(pos), ...lg(cur), SUB, CALL, 0, ...ls(pCnt),
                            ...lg(l), ...lg(bestL), GT_S, IF, VOID, ...lg(l), ...ls(bestL), END,
                            ...lg(bestL), ...lg(maxL), EQ, BR_IF, 4,
                          END,
                        END,
                      END,
                      ...lg(pW), ...lg(cur), ...c32(WMASK), AND, ...c32(2), SHL, ADD, ...ld32(OFF_MF_PREV2), ...ls(nxt),
                      ...lg(nxt), ...lg(cur), GE_S, BR_IF, 1,
                      ...lg(nxt), ...ls(cur),
                      BR, 0,
                    END,
                  END,
                END,
              END,
            END,

            ...flushPareto(),
            ...callInsertPos(lg(pos)),
          END, // continue-body

          ...lg(i), ...c32(1), ADD, ...ls(i),
          BR, 0,
        END,
      END,

      // mOff[B] = mTop; return mTop
      ...lg(pMOff), ...lg(B), ...c32(2), SHL, ADD, ...lg(mTop), ...st32(0),
      ...lg(mTop),
      END,
    ];
    return [...vec([[30, I32]]), ...body];
  };

  // ---- Function 3: runDp(
  //   0:B, 1:blockStart, 2:bpp, 3:hasSameP, 4:denseLimit, 5:exactDense, 6:fastIter,
  //   7:pData, 8:pSame1, 9:pSameP, 10:pWork,
  //   11:pMOff, 12:pMLen, 13:pMDist, 14:pMDistSym,
  //   15:pJumpDist, 16:pJumpRem,
  //   17:pDpCost, 18:pDpLen, 19:pDpDist
  // ) -> ()
  const fnRunDp = () => {
    const B = 0, blockStart = 1, bpp = 2, hasSameP = 3, denseLimit = 4, exactDense = 5, fastIter = 6;
    const pData = 7, pSame1 = 8, pSameP = 9, pW = 10;
    const pMOff = 11, pMLen = 12, pMDist = 13, pMDistSym = 14;
    const pJumpDist = 15, pJumpRem = 16;
    const pDpCost = 17, pDpLen = 18, pDpDist = 19;

    // Locals 20..47 (28 locals)
    const i = 20, jd = 21, K = 22, jds = 23, jumpSpan = 24, stepCost = 25, encK = 26;
    const limitC = 27, k = 28, c0 = 29, dest = 30, cc = 31;
    const base = 32, pos = 33, pStart = 34, pEnd = 35, d0 = 36, prevL = 37, p = 38, ml = 39, d = 40, dc = 41;
    const l = 42, lim = 43, s = 44, pCostI = 45, pLenI = 46, pDistI = 47;

    // Fast relaxation using precomputed pCostI = pDpCost + (i << 2), pLenI = pDpLen + (i << 1), pDistI = pDpDist + (i << 1)!
    const relaxL = (lExpr) => [
      ...lg(dc), ...lg(pW), ...lExpr, ...c32(2), SHL, ADD, ...ld32(OFF_LEN_COST), ADD, ...lt(cc),
      ...lg(pCostI), ...lExpr, ...c32(2), SHL, ADD, ...ld32(0),
      LT_S, IF, VOID,
        ...lg(pCostI), ...lExpr, ...c32(2), SHL, ADD, ...lg(cc), ...st32(0),
        ...lg(pLenI), ...lExpr, ...c32(1), SHL, ADD, ...lExpr, ...st16(0),
        ...lg(pDistI), ...lExpr, ...c32(1), SHL, ADD, ...lg(d), ...st16(0),
      END,
    ];

    const body = [
      // dpCost[0..B] = INF; dpCost[0] = 0
      ...c32(0), ...ls(i),
      LOOP, VOID,
        ...lg(pDpCost), ...lg(i), ...c32(2), SHL, ADD, ...c32(INF), ...st32(0),
        ...lg(i), ...c32(1), ADD, ...lt(i), ...lg(B), LE_S, BR_IF, 0,
      END,
      ...lg(pDpCost), ...c32(0), ...st32(0),

      // Main DP loop: for (i = 0; i < B; i++)
      ...c32(0), ...ls(i),
      BLOCK, VOID,
        LOOP, VOID,
          ...lg(i), ...lg(B), GE_S, BR_IF, 1,

          BLOCK, VOID, // continue-body
            // Exact O(1) Pareto-frontier 258-jump
            ...lg(pJumpDist), ...lg(i), ...c32(1), SHL, ADD, ...ld16(0), ...lt(jd),
            IF, VOID,
              ...lg(pJumpRem), ...lg(i), ...c32(1), SHL, ADD, ...ld16(0), ...c32(260), SUB, ...c32(258), DIV_S, ...lt(K),
              ...c32(1), GE_S, IF, VOID,
                ...lg(pW), ...lg(jd), ADD, ...ld8(OFF_DIST_SYM_LO), ...ls(jds),
                ...lg(K), ...c32(258), MUL, ...ls(jumpSpan),
                ...lg(K),
                  ...lg(pW), ...ld32(OFF_LEN_COST + 258 * 4),
                  ...lg(pW), ...lg(jds), ...c32(2), SHL, ADD, ...ld32(OFF_DSYM_COST),
                  ADD,
                MUL, ...ls(stepCost),
                ...lg(K), ...c32(0x8000), OR, ...ls(encK),
                ...c32(INF), ...ls(limitC),
                ...c32(257), ...ls(k),
                LOOP, VOID,
                  ...lg(pDpCost), ...lg(i), ...lg(k), ADD, ...c32(2), SHL, ADD, ...ld32(0), ...lt(c0),
                  ...lg(limitC), LT_S, IF, VOID,
                    ...lg(c0), ...c32(768), ADD, ...lt(cc),
                    ...lg(limitC), LT_S, IF, VOID, ...lg(cc), ...ls(limitC), END,
                    ...lg(i), ...lg(k), ADD, ...lg(jumpSpan), ADD, ...ls(dest),
                    ...lg(c0), ...lg(stepCost), ADD, ...lt(cc),
                    ...lg(pDpCost), ...lg(dest), ...c32(2), SHL, ADD, ...ld32(0),
                    LT_S, IF, VOID,
                      ...lg(pDpCost), ...lg(dest), ...c32(2), SHL, ADD, ...lg(cc), ...st32(0),
                      ...lg(pDpLen), ...lg(dest), ...c32(1), SHL, ADD, ...lg(encK), ...st16(0),
                      ...lg(pDpDist), ...lg(dest), ...c32(1), SHL, ADD, ...lg(jd), ...st16(0),
                    END,
                  END,
                  ...lg(k), ...c32(1), SUB, ...lt(k), ...c32(0), GE_S, BR_IF, 0,
                END,
                ...lg(i), ...lg(jumpSpan), ADD, ...c32(1), SUB, ...ls(i),
                BR, 2,
              END,
            END,

            ...lg(pDpCost), ...lg(i), ...c32(2), SHL, ADD, ...lt(pCostI), ...ld32(0), ...lt(base),
            ...c32(INF), EQ, BR_IF, 0,

            ...lg(pDpLen), ...lg(i), ...c32(1), SHL, ADD, ...ls(pLenI),
            ...lg(pDpDist), ...lg(i), ...c32(1), SHL, ADD, ...ls(pDistI),
            ...lg(blockStart), ...lg(i), ADD, ...ls(pos),

            // Literal transition i -> i + 1
            ...lg(base),
            ...lg(pW), ...lg(pData), ...lg(pos), ADD, ...ld8(0), ...c32(2), SHL, ADD, ...ld32(OFF_LL_COST),
            ADD, ...lt(cc),
            ...lg(pCostI), ...ld32(4),
            LT_S, IF, VOID,
              ...lg(pCostI), ...lg(cc), ...st32(4),
              ...lg(pLenI), ...c32(1), ...st16(2),
              ...lg(pDistI), ...c32(0), ...st16(2),
            END,

            ...lg(pMOff), ...lg(i), ...c32(2), SHL, ADD, ...ld32(0), ...ls(pStart),
            ...lg(pMOff), ...lg(i), ...c32(2), SHL, ADD, ...ld32(4), ...ls(pEnd),
            ...lg(pStart), ...lg(pEnd), EQ, BR_IF, 0,

            // Single-entry 258 fast-path near run tail
            ...lg(pEnd), ...lg(pStart), SUB, ...c32(1), EQ, IF, VOID,
              ...lg(pMLen), ...lg(pStart), ...c32(1), SHL, ADD, ...ld16(0), ...c32(258), EQ, IF, VOID,
                ...lg(pMDist), ...lg(pStart), ...c32(1), SHL, ADD, ...ld16(0), ...ls(d0),
                ...lg(d0), ...c32(1), EQ, IF, I32,
                  ...lg(pSame1), ...lg(pos), ...c32(1), SHL, ADD, ...ld16(0), ...c32(264), GT_S,
                ELSE,
                  ...lg(hasSameP), IF, I32,
                    ...lg(d0), ...lg(bpp), EQ, IF, I32,
                      ...lg(pos), ...lg(bpp), GE_S, IF, I32,
                        ...lg(pSameP), ...lg(pos), ...lg(bpp), SUB, ...c32(1), SHL, ADD, ...ld16(0), ...c32(264), GT_S,
                      ELSE, ...c32(0), END,
                    ELSE, ...c32(0), END,
                  ELSE, ...c32(0), END,
                END,
                IF, VOID,
                  ...lg(base),
                  ...lg(pW), ...ld32(OFF_LEN_COST + 258 * 4), ADD,
                  ...lg(pW), ...lg(pMDistSym), ...lg(pStart), ADD, ...ld8(0), ...c32(2), SHL, ADD, ...ld32(OFF_DSYM_COST), ADD,
                  ...lt(cc),
                  ...lg(pCostI), ...ld32(258 * 4),
                  LT_S, IF, VOID,
                    ...lg(pCostI), ...lg(cc), ...st32(258 * 4),
                    ...lg(pLenI), ...c32(258), ...st16(258 * 2),
                    ...lg(pDistI), ...lg(d0), ...st16(258 * 2),
                  END,
                  BR, 3,
                END,
              END,
            END,

            // Relax all Pareto match entries using precomputed mDistSym[p]!
            ...c32(2), ...ls(prevL),
            ...lg(pStart), ...ls(p),
            LOOP, VOID,
              ...lg(pMLen), ...lg(p), ...c32(1), SHL, ADD, ...ld16(0), ...ls(ml),
              ...lg(pMDist), ...lg(p), ...c32(1), SHL, ADD, ...ld16(0), ...ls(d),
              ...lg(base),
              ...lg(pW), ...lg(pMDistSym), ...lg(p), ADD, ...ld8(0), ...c32(2), SHL, ADD, ...ld32(OFF_DSYM_COST),
              ADD, ...ls(dc),

              ...lg(fastIter), IF, VOID,
                ...lg(prevL), ...c32(8), ADD, ...lt(lim),
                ...lg(ml), GT_S, IF, VOID, ...lg(ml), ...ls(lim), END,
                ...lg(prevL), ...c32(1), ADD, ...ls(l),
                ...lg(l), ...lg(lim), LE_S, IF, VOID,
                  LOOP, VOID,
                    ...relaxL(lg(l)),
                    ...lg(l), ...c32(1), ADD, ...lt(l), ...lg(lim), LE_S, BR_IF, 0,
                  END,
                END,
                ...lg(ml), ...lg(lim), GT_S, IF, VOID,
                  ...c32(0), ...ls(s),
                  BLOCK, VOID,
                    LOOP, VOID,
                      ...lg(pW), ...lg(s), ...c32(2), SHL, ADD, ...ld32(OFF_FAST_SPARSE), ...ls(l),
                      ...lg(l), ...lg(ml), ...c32(1), SUB, GE_S, BR_IF, 1,
                      ...lg(l), ...lg(lim), GT_S, IF, VOID, ...relaxL(lg(l)), END,
                      ...lg(s), ...c32(1), ADD, ...lt(s), ...c32(8), LT_S, BR_IF, 0,
                    END,
                  END,
                  ...relaxL(lg(ml)),
                END,
              ELSE,
                ...lg(exactDense), IF, I32, ...c32(1), ELSE, ...lg(ml), ...lg(prevL), SUB, ...lg(denseLimit), LE_S, END,
                IF, VOID,
                  ...lg(prevL), ...c32(1), ADD, ...ls(l),
                  ...lg(l), ...lg(ml), LE_S, IF, VOID,
                    LOOP, VOID,
                      ...relaxL(lg(l)),
                      ...lg(l), ...c32(1), ADD, ...lt(l), ...lg(ml), LE_S, BR_IF, 0,
                    END,
                  END,
                ELSE,
                  ...lg(ml), ...lg(denseLimit), LT_S, IF, I32, ...lg(ml), ELSE, ...lg(denseLimit), END, ...ls(lim),
                  ...lg(prevL), ...c32(1), ADD, ...ls(l),
                  ...lg(l), ...lg(lim), LE_S, IF, VOID,
                    LOOP, VOID,
                      ...relaxL(lg(l)),
                      ...lg(l), ...c32(1), ADD, ...lt(l), ...lg(lim), LE_S, BR_IF, 0,
                    END,
                  END,
                  ...c32(0), ...ls(s),
                  BLOCK, VOID,
                    LOOP, VOID,
                      ...lg(pW), ...lg(s), ...c32(2), SHL, ADD, ...ld32(OFF_SPARSE_LENS), ...ls(l),
                      ...lg(l), ...lg(ml), ...c32(2), SUB, GE_S, BR_IF, 1,
                      ...lg(l), ...lg(lim), GT_S, IF, VOID,
                        ...lg(l), ...lg(prevL), GT_S, IF, VOID, ...relaxL(lg(l)), END,
                      END,
                      ...lg(s), ...c32(1), ADD, ...lt(s), ...c32(17), LT_S, BR_IF, 0,
                    END,
                  END,
                  ...lg(ml), ...c32(2), SUB, ...lt(l), ...lg(prevL), ...c32(1), ADD, LT_S,
                  IF, VOID, ...lg(prevL), ...c32(1), ADD, ...ls(l), END,
                  LOOP, VOID,
                    ...relaxL(lg(l)),
                    ...lg(l), ...c32(1), ADD, ...lt(l), ...lg(ml), LE_S, BR_IF, 0,
                  END,
                END,
              END,

              ...lg(ml), ...ls(prevL),
              ...lg(p), ...c32(1), ADD, ...lt(p), ...lg(pEnd), LT_S, BR_IF, 0,
            END,
          END, // continue-body

          ...lg(i), ...c32(1), ADD, ...ls(i),
          BR, 0,
        END,
      END,
      END,
    ];
    return [...vec([[28, I32]]), ...body];
  };

  // Type section:
  // 0: (i32 x 4) -> i32   (insertPareto)
  // 1: (i32 x 9) -> ()    (insertPos)
  // 2: (i32 x 18) -> i32  (findMatches)
  // 3: (i32 x 20) -> ()   (runDp)
  const typeSec = sec(1, vec([
    [0x60, ...lebU(4), ...Array(4).fill(I32), 1, I32],
    [0x60, ...lebU(9), ...Array(9).fill(I32), 0],
    [0x60, ...lebU(18), ...Array(18).fill(I32), 1, I32],
    [0x60, ...lebU(20), ...Array(20).fill(I32), 0],
  ]));
  const impSec = sec(2, vec([[...encStr('e'), ...encStr('m'), 0x02, 0x00, ...lebU(64)]]));
  const funcSec = sec(3, vec([[0], [1], [2], [3]]));
  const expSec = sec(7, vec([
    [...encStr('findMatches'), 0x00, 2],
    [...encStr('runDp'), 0x00, 3],
  ]));
  const b0 = fnInsertPareto();
  const b1 = fnInsertPos();
  const b2 = fnFindMatches();
  const b3 = fnRunDp();
  const codeSec = sec(10, vec([
    [...lebU(b0.length), ...b0],
    [...lebU(b1.length), ...b1],
    [...lebU(b2.length), ...b2],
    [...lebU(b3.length), ...b3],
  ]));

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec, ...impSec, ...funcSec, ...expSec, ...codeSec,
  ]);
}

let cachedEngine = null;

export function getWasmEngine() {
  if (cachedEngine !== null) return cachedEngine;
  const mem = new WebAssembly.Memory({ initial: 512 }); // 32 MB initial, grows on demand (peak ~120 MB << 512 MB cap)
  const mod = new WebAssembly.Module(emitWasmModule());
  const inst = new WebAssembly.Instance(mod, { e: { m: mem } });
  cachedEngine = {
    mem,
    findMatches: inst.exports.findMatches,
    runDp: inst.exports.runDp,
    ensureBytes(bytes) {
      const needPages = (bytes + 65535) >>> 16;
      const curPages = mem.buffer.byteLength >>> 16;
      if (needPages > curPages) mem.grow(needPages - curPages);
    },
  };
  return cachedEngine;
}
