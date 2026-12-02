// Nonogram solver: exact line DP + propagation + probing + BP-guided decimation + DFS + local search.
// Deterministic: all budgets counted in DP work units, never the wall clock. PRNGs are seeded from puzzle content.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0, FIL = 1, EMP = 2;
const CAP = 1e12;
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// Deterministic PRNG (mulberry32).
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function puzzleSeed(p) {
  let h = 2166136261 >>> 0;
  const mix = (n) => { h ^= n & 0xff; h = Math.imul(h, 16777619); h ^= (n >>> 8) & 0xff; h = Math.imul(h, 16777619); };
  mix(p.W); mix(p.H);
  for (const c of p.rows) { mix(c.length); for (const v of c) mix(v); }
  for (const c of p.cols) { mix(c.length); for (const v of c) mix(v); }
  return h >>> 0;
}

// ---------- puzzle parsing ----------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W: w, H: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// ---------- exact line DP (counting) ----------
// Scratch buffers reused across calls (single-threaded).
const MAXL = 512, MAXK = 256, SW = MAXL + 1;
const scA = new Float64Array((MAXK + 1) * SW);
const scB = new Float64Array((MAXK + 1) * SW);
const scC = new Float64Array((MAXK + 1) * SW);
const scDiff = new Float64Array(MAXL + 1);
const scEP = new Int32Array(MAXL + 1), scFP = new Int32Array(MAXL + 1);

// Returns null on contradiction, else { fillWays, emptyWays, total } (capped counts).
// A[j][i]: ways for first j blocks in [0,i) with cell i-1 empty (or i==0).
// B[j][i]: ways for first j blocks in [0,i) with block j-1 ending exactly at i.
// C[m][i]: ways for blocks m..k-1 in [i,L) with clean start at i (cell i-1 empty or i==0).
function lineDP(line, clue) {
  const L = line.length, k = clue.length;
  const A = scA, B = scB, C = scC;
  for (let i = 0; i < L; i++) {
    scEP[i + 1] = scEP[i] + (line[i] === EMP ? 1 : 0);
    scFP[i + 1] = scFP[i] + (line[i] === FIL ? 1 : 0);
  }
  const noEmpty = (a, b) => scEP[b] - scEP[a] === 0;
  const noFill = (a, b) => scFP[b] - scFP[a] === 0;
  for (let i = 0; i <= L; i++) { A[i] = noFill(0, i) ? 1 : 0; B[i] = 0; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], jW = j * SW, pW = (j - 1) * SW;
    A[jW] = 0; B[jW] = 0;
    for (let i = 1; i <= L; i++) {
      A[jW + i] = line[i - 1] !== FIL ? Math.min(CAP, A[jW + i - 1] + B[jW + i - 1]) : 0;
      const s = i - len;
      B[jW + i] = s >= 0 && noEmpty(s, i) ? A[pW + s] : 0;
    }
  }
  const total = A[k * SW + L] + B[k * SW + L];
  if (total === 0) return null;
  for (let i = 0; i <= L; i++) C[k * SW + i] = noFill(i, L) ? 1 : 0;
  for (let m = k - 1; m >= 0; m--) {
    const len = clue[m], mW = m * SW, nW = (m + 1) * SW;
    C[mW + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FIL ? C[mW + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (e === L) v += m + 1 === k ? 1 : 0;
        else if (line[e] !== FIL) v += C[nW + e + 1];
      }
      C[mW + i] = Math.min(CAP, v);
    }
  }
  const fillWays = new Float64Array(L), emptyWays = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let ev = 0;
    for (let j = 0; j <= k; j++) ev += (A[j * SW + c] + B[j * SW + c]) * C[j * SW + c + 1];
    emptyWays[c] = Math.min(CAP, ev);
  }
  scDiff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], jW = j * SW, nW = (j + 1) * SW;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = A[jW + s];
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (e === L) right = j + 1 === k ? 1 : 0;
      else right = line[e] !== FIL ? C[nW + e + 1] : 0;
      if (right === 0) continue;
      const w = Math.min(CAP, left * right);
      scDiff[s] += w; scDiff[e] -= w;
    }
  }
  let runW = 0;
  for (let c = 0; c < L; c++) { runW += scDiff[c]; fillWays[c] = Math.min(CAP, runW); }
  for (let c = 0; c < L; c++) if (fillWays[c] === 0 && emptyWays[c] === 0) return null;
  return { fillWays, emptyWays, total: Math.min(CAP, total) };
}

const scFillW = new Float64Array(MAXL), scEmptyW = new Float64Array(MAXL);
// Total-only line DP (A/B forward pass; no C, no ways) for cheap feasibility checks.
function lineDPtotal(line, clue) {
  const L = line.length, k = clue.length;
  const A = scA, B = scB;
  for (let i = 0; i < L; i++) scEP[i + 1] = scEP[i] + (line[i] === EMP ? 1 : 0);
  const noEmpty = (a, b) => scEP[b] - scEP[a] === 0;
  let a0 = 1;
  A[0] = 1;
  for (let i = 1; i <= L; i++) { a0 = line[i - 1] !== FIL ? a0 : 0; A[i] = a0; B[i] = 0; }
  B[0] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], jW = j * SW, pW = (j - 1) * SW;
    A[jW] = 0; B[jW] = 0;
    for (let i = 1; i <= L; i++) {
      A[jW + i] = line[i - 1] !== FIL ? Math.min(CAP, A[jW + i - 1] + B[jW + i - 1]) : 0;
      const s = i - len;
      B[jW + i] = s >= 0 && noEmpty(s, i) ? A[pW + s] : 0;
    }
  }
  return Math.min(CAP, A[k * SW + L] + B[k * SW + L]);
}
// Full line DP that always computes A/B/C (also on contradiction) for explanation extraction.
// Uses the shared scratch buffers; results in scA/scB/scC are valid until the next DP call.
function lineDPFull(line, clue) {
  const L = line.length, k = clue.length;
  const A = scA, B = scB, C = scC;
  for (let i = 0; i < L; i++) {
    scEP[i + 1] = scEP[i] + (line[i] === EMP ? 1 : 0);
    scFP[i + 1] = scFP[i] + (line[i] === FIL ? 1 : 0);
  }
  const noEmpty = (a, b) => scEP[b] - scEP[a] === 0;
  const noFill = (a, b) => scFP[b] - scFP[a] === 0;
  for (let i = 0; i <= L; i++) { A[i] = noFill(0, i) ? 1 : 0; B[i] = 0; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], jW = j * SW, pW = (j - 1) * SW;
    A[jW] = 0; B[jW] = 0;
    for (let i = 1; i <= L; i++) {
      A[jW + i] = line[i - 1] !== FIL ? Math.min(CAP, A[jW + i - 1] + B[jW + i - 1]) : 0;
      const s = i - len;
      B[jW + i] = s >= 0 && noEmpty(s, i) ? A[pW + s] : 0;
    }
  }
  const total = Math.min(CAP, A[k * SW + L] + B[k * SW + L]);
  for (let i = 0; i <= L; i++) C[k * SW + i] = noFill(i, L) ? 1 : 0;
  for (let m = k - 1; m >= 0; m--) {
    const len = clue[m], mW = m * SW, nW = (m + 1) * SW;
    C[mW + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FIL ? C[mW + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (e === L) v += m + 1 === k ? 1 : 0;
        else if (line[e] !== FIL) v += C[nW + e + 1];
      }
      C[mW + i] = Math.min(CAP, v);
    }
  }
  const fillWays = scFillW, emptyWays = scEmptyW;
  fillWays.fill(0, 0, L); emptyWays.fill(0, 0, L);
  if (total > 0) {
    for (let c = 0; c < L; c++) {
      let ev = 0;
      for (let j = 0; j <= k; j++) ev += (A[j * SW + c] + B[j * SW + c]) * C[j * SW + c + 1];
      emptyWays[c] = Math.min(CAP, ev);
    }
    scDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j], jW = j * SW, nW = (j + 1) * SW;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = A[jW + s];
        if (left === 0) continue;
        const e = s + len;
        let right;
        if (e === L) right = j + 1 === k ? 1 : 0;
        else right = line[e] !== FIL ? C[nW + e + 1] : 0;
        if (right === 0) continue;
        const w = Math.min(CAP, left * right);
        scDiff[s] += w; scDiff[e] -= w;
      }
    }
    let runW = 0;
    for (let c = 0; c < L; c++) { runW += scDiff[c]; fillWays[c] = Math.min(CAP, runW); }
  }
  return { total, fillWays, emptyWays };
}

// Witness extraction: sets of assigned line positions witnessing DP zeros.
// Assumes lineDPFull(line, clue) just ran (scA/scB/scC current).
function makeWitnesses(line, clue) {
  const L = line.length, k = clue.length;
  const A = scA, B = scB, C = scC;
  const memoA = new Map(), memoB = new Map(), memoC = new Map();
  const firstFil = (a, b) => { for (let t = a; t < b; t++) if (line[t] === FIL) return t; return -1; };
  const firstEmp = (a, b) => { for (let t = a; t < b; t++) if (line[t] === EMP) return t; return -1; };
  function witA(j, i) {
    if (A[j * SW + i] > 0) return null;
    const key = j * SW + i;
    if (memoA.has(key)) return memoA.get(key);
    let r;
    if (j === 0) { const t = firstFil(0, i); r = t >= 0 ? [t] : []; }
    else if (i === 0) r = [];
    else if (line[i - 1] === FIL) r = [i - 1];
    else r = [...new Set([...witA(j, i - 1), ...witB(j, i - 1)])];
    memoA.set(key, r); return r;
  }
  function witB(j, i) {
    if (B[j * SW + i] > 0) return null;
    const key = j * SW + i;
    if (memoB.has(key)) return memoB.get(key);
    const len = clue[j - 1], s = i - len;
    let r;
    if (s < 0) r = [];
    else { const t = firstEmp(s, i); r = t >= 0 ? [t] : witA(j - 1, s); }
    memoB.set(key, r); return r;
  }
  function witC(m, i) {
    if (C[m * SW + i] > 0) return null;
    const key = m * SW + i;
    if (memoC.has(key)) return memoC.get(key);
    let r;
    if (m === k) { const t = firstFil(i, L); r = t >= 0 ? [t] : []; }
    else if (i >= L) r = [];
    else {
      const skip = line[i] === FIL ? [i] : witC(m, i + 1);
      const len = clue[m], e = i + len;
      let block;
      if (e > L) block = [];
      else {
        const t = firstEmp(i, e);
        if (t >= 0) block = [t];
        else if (e === L) block = m + 1 === k ? null : [];
        else if (line[e] === FIL) block = [e];
        else block = witC(m + 1, e + 1);
      }
      r = block === null ? skip : [...new Set([...skip, ...block])];
    }
    memoC.set(key, r); return r;
  }
  return { witA, witB, witC };
}

// Explanation (assigned positions) for a line contradiction; lineDPFull must have run with total 0.
function explainContradiction(line, clue) {
  const L = line.length, k = clue.length;
  const { witA, witB } = makeWitnesses(line, clue);
  const s = new Set(witA(k, L));
  if (k >= 1) for (const t of witB(k, L)) s.add(t);
  return [...s];
}

// Explanation for cell i forced empty (fillWays[i] === 0); lineDPFull must have run.
function explainForcedEmpty(line, clue, i, wit) {
  const L = line.length, k = clue.length;
  const { witA, witC } = wit || makeWitnesses(line, clue);
  const A = scA;
  const s = new Set();
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let st = Math.max(0, i - len + 1); st <= i && st + len <= L; st++) {
      const e = st + len;
      let emp = -1;
      for (let t = st; t < e; t++) if (line[t] === EMP) { emp = t; break; }
      if (emp >= 0) { s.add(emp); continue; }
      if (A[(j - 1) * SW + st] === 0) { for (const t of witA(j - 1, st)) s.add(t); continue; }
      if (e === L) continue; // j < k here (j === k would be a feasible placement)
      if (line[e] === FIL) { s.add(e); continue; }
      for (const t of witC(j, e + 1)) s.add(t);
    }
  }
  return [...s];
}

// ---------- weighted line DP for belief propagation ----------
// wf/we: per-cell weights in [0,1], max(wf,we)=1 for free cells; forced cells have a zero weight.
// Returns {F,E} (weight with cell filled / empty) or null when no placement has positive weight.
const scPw = new Float64Array(MAXL + 1), scZc = new Int32Array(MAXL + 1);
function weightedDP(wf, we, clue, L) {
  const k = clue.length;
  const A = scA, B = scB, C = scC;
  scPw[0] = 1; scZc[0] = 0;
  for (let i = 0; i < L; i++) { scPw[i + 1] = scPw[i] * (wf[i] === 0 ? 1 : wf[i]); scZc[i + 1] = scZc[i] + (wf[i] === 0 ? 1 : 0); }
  const prodF = (a, b) => (scZc[b] - scZc[a] > 0 ? 0 : scPw[b] / scPw[a]);
  for (let i = 0; i <= L; i++) { A[i] = i === 0 ? 1 : A[i - 1] * we[i - 1]; B[i] = 0; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], jW = j * SW, pW = (j - 1) * SW;
    A[jW] = 0; B[jW] = 0;
    for (let i = 1; i <= L; i++) {
      A[jW + i] = we[i - 1] * (A[jW + i - 1] + B[jW + i - 1]);
      const s = i - len;
      B[jW + i] = s >= 0 ? A[pW + s] * prodF(s, i) : 0;
    }
  }
  const Z = A[k * SW + L] + B[k * SW + L];
  if (!(Z > 0)) return null;
  C[k * SW + L] = 1;
  for (let i = L - 1; i >= 0; i--) C[k * SW + i] = we[i] * C[k * SW + i + 1];
  for (let m = k - 1; m >= 0; m--) {
    const len = clue[m], mW = m * SW, nW = (m + 1) * SW;
    C[mW + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = we[i] * C[mW + i + 1];
      const e = i + len;
      if (e <= L) {
        const pf = prodF(i, e);
        if (pf > 0) v += pf * (e === L ? (m + 1 === k ? 1 : 0) : we[e] * C[nW + e + 1]);
      }
      C[mW + i] = v;
    }
  }
  const F = new Float64Array(L), E = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    let ev = 0;
    for (let j = 0; j <= k; j++) ev += (A[j * SW + c] + B[j * SW + c]) * C[j * SW + c + 1];
    E[c] = we[c] * ev;
  }
  scDiff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j], jW = j * SW, nW = (j + 1) * SW;
    for (let s = 0; s + len <= L; s++) {
      const left = A[jW + s];
      if (left === 0) continue;
      const pf = prodF(s, s + len);
      if (pf === 0) continue;
      const e = s + len;
      const right = e === L ? (j + 1 === k ? 1 : 0) : we[e] * C[nW + e + 1];
      if (right === 0) continue;
      const w = left * pf * right;
      scDiff[s] += w; scDiff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) { run += scDiff[c]; F[c] = run; }
  return { F, E };
}

// ---------- min-flip line DP for local search ----------
// line01: current 0/1 assignment. Returns {cost, placement, flipGain} where flipGain[c] =
// cost - (min cost over placements with cell c flipped vs current). flipGain>0: flipping c can
// strictly improve this line; ==0: sideways; <0: worsens this line in every placement.
const scOnes = new Int32Array(MAXL + 1);
function minFlipLine(line01, clue, L) {
  const k = clue.length;
  const A = scA, B = scB, C = scC;
  scOnes[0] = 0;
  for (let i = 0; i < L; i++) scOnes[i + 1] = scOnes[i] + line01[i];
  const blockCost = (a, b) => (b - a) - (scOnes[b] - scOnes[a]);
  const emptyCost = (i) => line01[i];
  for (let i = 0; i <= L; i++) { A[i] = scOnes[i]; B[i] = Infinity; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1], jW = j * SW, pW = (j - 1) * SW;
    A[jW] = Infinity; B[jW] = Infinity;
    for (let i = 1; i <= L; i++) {
      A[jW + i] = Math.min(A[jW + i - 1], B[jW + i - 1]) + emptyCost(i - 1);
      const s = i - len;
      B[jW + i] = s >= 0 ? A[pW + s] + blockCost(s, i) : Infinity;
    }
  }
  const cost = Math.min(A[k * SW + L], B[k * SW + L]);
  // C[m][i]: min cost for blocks m..k-1 in [i,L) with clean start at i.
  C[k * SW + L] = 0;
  for (let i = L - 1; i >= 0; i--) C[k * SW + i] = C[k * SW + i + 1] + emptyCost(i);
  for (let m = k - 1; m >= 0; m--) {
    const len = clue[m], mW = m * SW, nW = (m + 1) * SW;
    C[mW + L] = Infinity;
    for (let i = L - 1; i >= 0; i--) {
      let v = C[mW + i + 1] + emptyCost(i);
      const e = i + len;
      if (e <= L) {
        const rest = e === L ? (m + 1 === k ? 0 : Infinity) : emptyCost(e) + C[nW + e + 1];
        v = Math.min(v, blockCost(i, e) + rest);
      }
      C[mW + i] = v;
    }
  }
  const flipGain = new Float64Array(L);
  for (let c = 0; c < L; c++) {
    // min cost with c empty
    let bestEmpty = Infinity;
    for (let j = 0; j <= k; j++) bestEmpty = Math.min(bestEmpty, Math.min(A[j * SW + c], B[j * SW + c]) + C[j * SW + c + 1]);
    bestEmpty += emptyCost(c);
    // min cost with c filled: min over placements covering c
    let bestFilled = Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j], jW = j * SW, nW = (j + 1) * SW;
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= L; s++) {
        const e = s + len;
        const rest = e === L ? (j + 1 === k ? 0 : Infinity) : emptyCost(e) + C[nW + e + 1];
        const v = A[jW + s] + blockCost(s, e) + rest;
        if (v < bestFilled) bestFilled = v;
      }
    }
    const flippedCost = line01[c] === 1 ? bestEmpty : bestFilled;
    flipGain[c] = cost - flippedCost;
  }
  // Reconstruct one min-cost placement by walking back from (k, L).
  const placement = new Int8Array(L);
  let j = k, i = L, state = B[k * SW + L] <= A[k * SW + L] ? 'B' : 'A';
  while (i > 0) {
    if (j === 0) { i--; continue; }
    if (state === 'B') {
      const len = clue[j - 1], s = i - len;
      for (let c = s; c < i; c++) placement[c] = 1;
      i = s; j--; state = 'A';
    } else {
      const jW = j * SW;
      state = B[jW + i - 1] < A[jW + i - 1] ? 'B' : 'A';
      i--;
    }
  }
  return { cost, placement, flipGain };
}

// Enumerate placements of a line (arrays of 0/1), capped at `cap`.
function linePlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const out = [];
  const cur = new Int8Array(L);
  const suffixMin = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixMin[j] = suffixMin[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  function rec(pos, j) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FIL) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const lastStart = L - suffixMin[j];
    for (let s = pos; s <= lastStart; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) if (line[i] === FIL) { ok = false; break; }
      if (!ok) break;
      for (let i = s; i < s + len; i++) if (line[i] === EMP) { ok = false; break; }
      if (!ok) continue;
      const e = s + len;
      if (e < L && line[e] === FIL) continue;
      for (let i = s; i < e; i++) cur[i] = 1;
      rec(e + (e < L ? 1 : 0), j + 1);
      for (let i = s; i < e; i++) cur[i] = 0;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ---------- solver ----------
// ---------- CDCL SAT solver (deterministic, conflict-budgeted) ----------
// Lit encoding: lit = 2*var + sign, var >= 1, sign 0 = x, 1 = not x. Negation: lit ^ 1.
class CDCL {
  constructor(nVars) {
    this.nVars = nVars;
    this.assigns = new Int8Array(nVars + 1); // 0 unassigned, 1 true, -1 false
    this.level = new Int32Array(nVars + 1);
    this.reason = new Int32Array(nVars + 1).fill(-1);
    this.phase = new Int8Array(nVars + 1); // saved phase: 1 true, -1 false
    this.activity = new Float64Array(nVars + 1);
    this.seen = new Uint8Array(nVars + 1);
    this.trail = [];
    this.trailLim = [];
    this.qhead = 0;
    this.ca = []; // clause allocator: [size, lbd, lit0, lit1, ...] per clause; cref = offset
    this.watches = new Array(2 * (nVars + 1) + 2);
    for (let i = 0; i < this.watches.length; i++) this.watches[i] = [];
    this.binWatches = new Array(2 * (nVars + 1) + 2); // packed: otherLit * 8388608 + cref
    for (let i = 0; i < this.binWatches.length; i++) this.binWatches[i] = [];
    this.learned = []; // crefs of learned clauses
    this.deleted = new Set();
    this.varInc = 1;
    this.conflicts = 0;
    this.ok = true;
    // Binary heap over branching vars by activity (ties: smaller var first).
    this.branchable = new Uint8Array(nVars + 1).fill(1);
    this.heap = [];
    this.heapPos = new Int32Array(nVars + 1).fill(-1);
    for (let v = 1; v <= nVars; v++) { this.heapPos[v] = this.heap.length; this.heap.push(v); }
    for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
  }
  heapLess(a, b) { const d = this.activity[a] - this.activity[b]; return d !== 0 ? d > 0 : a < b; }
  heapSwap(i, j) { const h = this.heap; const a = h[i], b = h[j]; h[i] = b; h[j] = a; this.heapPos[a] = j; this.heapPos[b] = i; }
  heapUp(i) { const h = this.heap; while (i > 0) { const p = (i - 1) >> 1; if (!this.heapLess(h[i], h[p])) break; this.heapSwap(i, p); i = p; } }
  heapDown(i) { const h = this.heap; for (;;) { let l = 2 * i + 1, r = l + 1, m = i; if (l < h.length && this.heapLess(h[l], h[m])) m = l; if (r < h.length && this.heapLess(h[r], h[m])) m = r; if (m === i) break; this.heapSwap(i, m); i = m; } }
  heapInsert(v) { if (this.heapPos[v] >= 0 || !this.branchable[v]) return; this.heapPos[v] = this.heap.length; this.heap.push(v); this.heapUp(this.heap.length - 1); }
  setBranchVars(vars) {
    this.branchable.fill(0);
    for (const v of vars) this.branchable[v] = 1;
    this.heap = []; this.heapPos.fill(-1);
    for (const v of vars) if (this.assigns[v] === 0) { this.heapPos[v] = this.heap.length; this.heap.push(v); }
    for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
  }
  heapPopMax() {
    const h = this.heap; if (h.length === 0) return 0;
    const top = h[0], last = h.pop(); this.heapPos[top] = -1;
    if (h.length > 0) { h[0] = last; this.heapPos[last] = 0; this.heapDown(0); }
    return top;
  }
  varBump(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) { for (let i = 1; i <= this.nVars; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; }
    const p = this.heapPos[v]; if (p >= 0) this.heapUp(p);
  }
  litVal(lit) { const a = this.assigns[lit >> 1]; if (a === 0) return 0; return ((lit & 1) === 0) === (a > 0) ? 1 : -1; }
  enqueue(lit, reason) {
    const v = lit >> 1, val = this.litVal(lit);
    if (val !== 0) return val > 0;
    this.assigns[v] = (lit & 1) === 0 ? 1 : -1;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reason;
    this.trail.push(lit);
    return true;
  }
  addClause(lits, learned, lbd) {
    const cref = this.ca.length;
    this.ca.push(lits.length, lbd || 0);
    for (const l of lits) this.ca.push(l);
    if (lits.length === 2) {
      this.binWatches[lits[0] ^ 1].push(lits[1] * 8388608 + cref);
      this.binWatches[lits[1] ^ 1].push(lits[0] * 8388608 + cref);
    } else if (lits.length > 2) {
      this.watches[lits[0] ^ 1].push(cref * 2097152 + lits[1]);
      this.watches[lits[1] ^ 1].push(cref * 2097152 + lits[0]);
    }
    if (learned) this.learned.push(cref);
    return cref;
  }
  addUnit(lit) { if (!this.enqueue(lit, -1)) this.ok = false; }
  propagate() {
    const ca = this.ca;
    while (this.qhead < this.trail.length) {
      const p = this.trail[this.qhead++];
      const bws = this.binWatches[p];
      for (let i = 0; i < bws.length; i++) {
        const packed = bws[i];
        const other = (packed / 8388608) | 0;
        const val = this.litVal(other);
        if (val === 1) continue;
        const cref = packed % 8388608;
        if (this.deleted.has(cref)) continue;
        if (val === -1) return cref;
        // Keep the implied literal at clause index 0 (analyze() relies on it).
        if (ca[cref + 2] !== other) { const t = ca[cref + 2]; ca[cref + 2] = ca[cref + 3]; ca[cref + 3] = t; }
        if (!this.enqueue(other, cref)) return cref;
      }
      const ws = this.watches[p];
      let i = 0, j = 0;
      while (i < ws.length) {
        const packed = ws[i];
        const blocker = packed % 2097152;
        if (this.litVal(blocker) === 1) { ws[j++] = packed; i++; continue; }
        const cref = (packed / 2097152) | 0;
        if (this.deleted.has(cref)) { i++; continue; }
        const size = ca[cref];
        const base = cref + 2;
        // Ensure ca[base+1] is the watched lit that became false (p negated is watched).
        const falseLit = p ^ 1;
        if (ca[base] === falseLit) { ca[base] = ca[base + 1]; ca[base + 1] = falseLit; }
        i++;
        if (this.litVal(ca[base]) === 1) { ws[j++] = cref * 2097152 + ca[base]; continue; }
        let found = false;
        for (let k = 2; k < size; k++) {
          if (this.litVal(ca[base + k]) !== -1) {
            const tmp = ca[base + 1]; ca[base + 1] = ca[base + k]; ca[base + k] = tmp;
            this.watches[ca[base + 1] ^ 1].push(cref * 2097152 + ca[base]);
            found = true; break;
          }
        }
        if (found) continue;
        ws[j++] = cref * 2097152 + ca[base];
        if (this.litVal(ca[base]) === -1) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return cref;
        }
        if (!this.enqueue(ca[base], cref)) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return cref;
        }
      }
      ws.length = j;
    }
    return -1;
  }
  analyze(confl) {
    const ca = this.ca;
    const learnt = [0];
    const seen = this.seen;
    let pathC = 0, p = 0;
    let idx = this.trail.length - 1;
    const dl = this.trailLim.length;
    const levels = new Set();
    do {
      const size = ca[confl], base = confl + 2;
      for (let k = p === 0 ? 0 : 1; k < size; k++) {
        const q = ca[base + k], v = q >> 1;
        if (!seen[v] && this.level[v] > 0) {
          this.varBump(v);
          seen[v] = 1;
          if (this.level[v] >= dl) pathC++;
          else { learnt.push(q); levels.add(this.level[v]); }
        }
      }
      while (!seen[this.trail[idx] >> 1]) idx--;
      p = this.trail[idx--];
      seen[p >> 1] = 0;
      pathC--;
      confl = this.reason[p >> 1];
    } while (pathC > 0);
    learnt[0] = p ^ 1;
    levels.add(dl);
    for (const l of learnt) seen[l >> 1] = 0;
    // Clause minimization: drop literals whose reasons resolve within the learnt set.
    if (learnt.length > 2) {
      const seen2 = this.seen2 || (this.seen2 = new Uint8Array(this.nVars + 1));
      let abstractLevels = 0;
      for (let i = 1; i < learnt.length; i++) abstractLevels |= 1 << (this.level[learnt[i] >> 1] % 32);
      for (const l of learnt) seen2[l >> 1] = 1;
      const out = [learnt[0]];
      for (let i = 1; i < learnt.length; i++) {
        if (!this.litRedundant(learnt[i], abstractLevels, seen2)) out.push(learnt[i]);
      }
      for (const l of learnt) seen2[l >> 1] = 0;
      const lv = new Set();
      for (const l of out) lv.add(this.level[l >> 1]);
      return { learnt: out, lbd: lv.size };
    }
    return { learnt, lbd: levels.size };
  }
  litRedundant(lit, abstractLevels, seen2) {
    const ca = this.ca;
    const stack = [lit];
    const touched = [];
    while (stack.length > 0) {
      const v = stack.pop() >> 1;
      const cref = this.reason[v];
      if (cref < 0) { for (const t of touched) seen2[t] = 0; return false; }
      const size = ca[cref], base = cref + 2;
      for (let k = 1; k < size; k++) {
        const q = ca[base + k], qv = q >> 1;
        if (seen2[qv] || this.level[qv] === 0) continue;
        if (this.reason[qv] >= 0 && (abstractLevels & (1 << (this.level[qv] % 32))) !== 0) {
          seen2[qv] = 1; touched.push(qv); stack.push(q);
        } else { for (const t of touched) seen2[t] = 0; return false; }
      }
    }
    for (const t of touched) seen2[t] = 0;
    return true;
  }
  cancelUntil(level) {
    if (this.trailLim.length <= level) return;
    const target = this.trailLim[level];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i] >> 1;
      this.phase[v] = this.assigns[v];
      this.assigns[v] = 0;
      this.reason[v] = -1;
      this.heapInsert(v);
    }
    this.trail.length = target;
    this.qhead = Math.min(this.qhead, target);
    this.trailLim.length = level;
  }
  reduceDB() {
    const ca = this.ca;
    const scored = [];
    for (const cref of this.learned) {
      if (this.deleted.has(cref)) continue;
      const lbd = ca[cref + 1], size = ca[cref];
      if (lbd <= 3) continue;
      // Keep clauses that are reasons for current assignments.
      const base = cref + 2;
      const uip = ca[base] >> 1;
      if (this.reason[uip] === cref && this.assigns[uip] !== 0) continue;
      scored.push({ cref, lbd, size });
    }
    scored.sort((a, b) => b.lbd - a.lbd || b.size - a.size || a.cref - b.cref);
    const remove = Math.floor(scored.length * 0.6);
    for (let i = 0; i < remove; i++) this.deleted.add(scored[i].cref);
    this.learned = this.learned.filter((c) => !this.deleted.has(c));
  }
  // Returns true (SAT), false (UNSAT), null (conflict budget exhausted).
  search(maxConflicts) {
    if (!this.ok) return false;
    // Glucose-style LBD restarts: restart when recent learnt-clause quality drops.
    let sinceRestart = 0;
    let lbdSum = 0, lbdCount = 0;
    const recentLbd = [];
    let recentSum = 0;
    let localConflicts = 0;
    for (;;) {
      const confl = this.propagate();
      if (confl === -3) return false;
      if (confl >= 0) {
        this.conflicts++; localConflicts++; sinceRestart++;
        if (localConflicts >= maxConflicts) { this.cancelUntil(0); return null; }
        if (this.trailLim.length === 0) return false;
        const { learnt, lbd } = this.analyze(confl);
        let btLevel = 0;
        for (let i = 1; i < learnt.length; i++) btLevel = Math.max(btLevel, this.level[learnt[i] >> 1]);
        this.cancelUntil(btLevel);
        if (learnt.length === 1) { if (!this.enqueue(learnt[0], -1)) return false; }
        else { const cref = this.addClause(learnt, true, lbd); this.enqueue(learnt[0], cref); }
        this.varInc *= 1.05;
        if (this.conflicts % 2000 === 0) this.reduceDB();
        lbdSum += lbd; lbdCount++;
        recentLbd.push(lbd); recentSum += lbd;
        if (recentLbd.length > 50) recentSum -= recentLbd.shift();
        if (sinceRestart >= 50 && recentLbd.length >= 50 && recentSum / 50 > (lbdSum / lbdCount) * 1.2) {
          this.cancelUntil(0);
          sinceRestart = 0;
        }
      } else {
        // Pick branching variable.
        let v = 0;
        while (this.heap.length > 0) { const cand = this.heapPopMax(); if (this.assigns[cand] === 0) { v = cand; break; } }
        if (v === 0) return true;
        this.trailLim.push(this.trail.length);
        const lit = 2 * v + (this.phase[v] > 0 ? 0 : 1);
        this.enqueue(lit, -1);
      }
    }
  }
}

// Build the SAT encoding for a puzzle. fixed: Int8Array grid (FIL/EMP cells become units).
// beliefs: Float64Array or null (initial phases/activities for cell vars).
function buildNonogramSAT(p, fixed, beliefs) {
  const { W, H } = p;
  const nCells = W * H;
  let nextVar = nCells;
  const clauses = [];
  const units = [];
  const cellVar = (c) => c + 1;
  const addLine = (clue, cells) => {
    const L = cells.length, k = clue.length;
    const prefix = [0]; for (let j = 0; j < k; j++) prefix.push(prefix[j] + clue[j]);
    const suffix = new Array(k + 1).fill(0); for (let j = k - 1; j >= 0; j--) suffix[j] = suffix[j + 1] + clue[j];
    const minA = (j) => (j === 0 ? 0 : prefix[j] + (j - 1) + 1);
    const minB = (j) => prefix[j] + (j - 1);
    const maxA = (j) => L - (suffix[j] + Math.max(0, k - j - 1));
    const maxB = (j) => (j >= k ? L : L - (1 + suffix[j] + Math.max(0, k - j - 1)));
    // Allocate aux vars only inside valid ranges; 0 = constant false.
    const A = [], B = [];
    for (let j = 0; j <= k; j++) {
      A.push(new Array(L + 1).fill(0)); B.push(new Array(L + 1).fill(0));
      for (let i = 0; i <= L; i++) {
        if (i >= minA(j) && i <= maxA(j)) A[j][i] = ++nextVar;
        if (j >= 1 && i >= minB(j) && i <= maxB(j)) B[j][i] = ++nextVar;
      }
    }
    const lit = (v, pos) => (v === 0 ? (pos ? -1 : -2) : 2 * v + (pos ? 0 : 1)); // -1 false, -2 true
    const pushClause = (lits) => {
      const out = [];
      for (const l of lits) { if (l === -2) return; if (l !== -1) out.push(l); }
      if (out.length === 0) { units.push(2); units.push(3); return; } // unsatisfiable marker (never expected)
      if (out.length === 1) units.push(out[0]); else clauses.push(out);
    };
    pushClause([lit(A[0][0], true)]);
    for (let i = 1; i <= L; i++) {
      const c = cellVar(cells[i - 1]);
      pushClause([lit(A[0][i], false), lit(c, false)]);
      pushClause([lit(A[0][i], false), lit(A[0][i - 1], true)]);
      pushClause([lit(c, true), lit(A[0][i - 1], false), lit(A[0][i], true)]);
      for (let j = 1; j <= k; j++) {
        pushClause([lit(A[j][i], false), lit(c, false)]);
        pushClause([lit(A[j][i], false), lit(A[j][i - 1], true), lit(B[j][i - 1], true)]);
        pushClause([lit(c, true), lit(A[j][i - 1], false), lit(A[j][i], true)]);
        pushClause([lit(c, true), lit(B[j][i - 1], false), lit(A[j][i], true)]);
      }
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let e = len; e <= L; e++) {
        if (B[j][e] === 0) continue;
        const s = e - len;
        pushClause([lit(B[j][e], false), lit(A[j - 1][s], true)]);
        const big = [lit(A[j - 1][s], false)];
        for (let t = s; t < e; t++) { pushClause([lit(B[j][e], false), lit(cellVar(cells[t]), true)]); big.push(lit(cellVar(cells[t]), false)); }
        big.push(lit(B[j][e], true));
        pushClause(big);
      }
    }
    if (k === 0) pushClause([lit(A[0][L], true)]);
    else pushClause([lit(A[k][L], true), lit(B[k][L], true)]);
  };
  for (let y = 0; y < H; y++) { const cells = []; for (let x = 0; x < W; x++) cells.push(y * W + x); addLine(p.rows[y], cells); }
  for (let x = 0; x < W; x++) { const cells = []; for (let y = 0; y < H; y++) cells.push(y * W + x); addLine(p.cols[x], cells); }
  for (let c = 0; c < nCells; c++) {
    if (fixed[c] === FIL) units.push(2 * cellVar(c));
    else if (fixed[c] === EMP) units.push(2 * cellVar(c) + 1);
  }
  const sat = new CDCL(nextVar);
  for (const cl of clauses) sat.addClause(cl, false, 0);
  for (const u of units) sat.addUnit(u);
  // Branch on cell vars only: A/B aux vars are functionally determined by the cells.
  const cellVars = [];
  for (let c = 0; c < nCells; c++) cellVars.push(cellVar(c));
  sat.setBranchVars(cellVars);
  if (beliefs) {
    for (let c = 0; c < nCells; c++) {
      const v = cellVar(c);
      sat.phase[v] = beliefs[c] >= 0 ? 1 : -1;
      sat.activity[v] = Math.abs(clamp(beliefs[c], -12, 12));
    }
    for (let i = (sat.heap.length >> 1) - 1; i >= 0; i--) sat.heapDown(i);
  }
  return sat;
}

// CDCL with line-DP theory propagation: branching on cells, exact DP arc consistency,
// explanations generated as theory lemmas. Deterministic (conflict-budgeted).
class TheorySolver extends CDCL {
  constructor(p, beliefs) {
    super(p.W * p.H);
    this.p = p;
    this.g = new Int8Array(p.W * p.H);
    this.gridHead = 0;
    this.theoryHead = 0;
    this.dpCalls = 0;
    this.lemmaSet = new Map();
    if (beliefs) {
      for (let c = 0; c < beliefs.length; c++) {
        this.phase[c + 1] = beliefs[c] >= 0 ? 1 : -1;
        this.activity[c + 1] = Math.abs(clamp(beliefs[c], -12, 12));
      }
      for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
    }
  }
  syncGrid() {
    for (let i = this.gridHead; i < this.trail.length; i++) {
      const lit = this.trail[i];
      this.g[(lit >> 1) - 1] = (lit & 1) === 0 ? FIL : EMP;
    }
    this.gridHead = this.trail.length;
  }
  cancelUntil(level) {
    const removed = this.trail.slice(this.trailLim[level] ?? this.trail.length);
    super.cancelUntil(level);
    for (const lit of removed) this.g[(lit >> 1) - 1] = UNK;
    this.gridHead = this.trail.length;
    if (this.theoryHead > this.trail.length) this.theoryHead = this.trail.length;
  }
  propagate() {
    for (;;) {
      const confl = super.propagate();
      if (confl >= 0) return confl;
      this.syncGrid();
      const dirtyRows = new Set(), dirtyCols = new Set();
      for (let i = this.theoryHead; i < this.trail.length; i++) {
        const cell = (this.trail[i] >> 1) - 1;
        dirtyRows.add((cell / this.p.W) | 0); dirtyCols.add(cell % this.p.W);
      }
      this.theoryHead = this.trail.length;
      if (dirtyRows.size === 0 && dirtyCols.size === 0) return -1;
      const trailBefore = this.trail.length;
      for (const y of dirtyRows) { const r = this.theoryLine('r', y); if (r !== -1) return r; }
      for (const x of dirtyCols) { const r = this.theoryLine('c', x); if (r !== -1) return r; }
      if (this.trail.length === trailBefore) return -1;
    }
  }
  // Add a theory lemma (deduped, managed like a learnt clause). Returns its cref.
  addLemma(clause) {
    // Key includes the head literal (index 0 = implied lit for reasons).
    const key = clause[0] + '|' + clause.slice(1).sort((a, b) => a - b).join(',');
    const existing = this.lemmaSet.get(key);
    if (existing !== undefined && !this.deleted.has(existing)) {
      // Propagation may have swapped watched lits; the reason invariant needs clause[0] at index 0.
      if (this.ca[existing + 2] === clause[0]) return existing;
      if (this.ca[existing + 3] === clause[0]) { const t = this.ca[existing + 2]; this.ca[existing + 2] = this.ca[existing + 3]; this.ca[existing + 3] = t; return existing; }
      // Head lit moved deeper: fall through and add a fresh copy.
    }
    const levels = new Set();
    for (const l of clause) levels.add(this.level[l >> 1]);
    const cref = this.addClause(clause, true, levels.size);
    this.lemmaSet.set(key, cref);
    return cref;
  }
  // Returns -1 (ok), -3 (structural UNSAT), or a conflict clause cref.
  theoryLine(kind, idx) {
    const p = this.p, W = p.W, H = p.H;
    const L = kind === 'r' ? W : H;
    const clue = kind === 'r' ? p.rows[idx] : p.cols[idx];
    const line = new Int8Array(L);
    const cellOf = (i) => (kind === 'r' ? idx * W + i : i * W + idx);
    for (let i = 0; i < L; i++) line[i] = this.g[cellOf(i)];
    // Skip lines whose content is unchanged since the last check that found nothing new.
    if (!this.lineSig) this.lineSig = new Map();
    let sig = kind + idx + ':';
    for (let i = 0; i < L; i++) sig += line[i];
    if (this.lineSig.get(kind + idx) === sig) return -1;
    this.dpCalls++;
    const dp = lineDPFull(line, clue);
    const negLit = (pos) => { const v = cellOf(pos) + 1; return this.assigns[v] > 0 ? 2 * v + 1 : 2 * v; };
    if (dp.total === 0) {
      let expl = explainContradiction(line, clue);
      expl = this.minimizeExpl(line, clue, expl, (l2) => lineDPtotal(l2, clue) === 0);
      if (expl.length === 0) return -3;
      return this.addLemma(expl.map(negLit));
    }
    // Collect forced cells and explanations from the initial DP first (scratch-safe order):
    // forced-empty explanations use current scratch; forced-filled need their own DP runs.
    const forced = [];
    const wit = makeWitnesses(line, clue);
    for (let i = 0; i < L; i++) {
      if (line[i] !== UNK) continue;
      if (dp.fillWays[i] === 0) forced.push({ i, lit: 2 * (cellOf(i) + 1) + 1, expl: explainForcedEmpty(line, clue, i, wit), kind: 'e' });
      else if (dp.emptyWays[i] === 0) forced.push({ i, lit: 2 * (cellOf(i) + 1), expl: null, kind: 'f' });
    }
    for (const f of forced) {
      if (f.kind !== 'f') continue;
      const line2 = line.slice(); line2[f.i] = EMP;
      this.dpCalls++;
      const dp2 = lineDPFull(line2, clue);
      if (dp2.total !== 0) { f.expl = null; continue; } // cannot happen if emptyWays[i] === 0
      f.expl = explainContradiction(line2, clue).filter((t) => t !== f.i);
    }
    for (const f of forced) {
      if (!f.expl) continue;
      let expl = f.expl;
      if (expl.length > 8) {
        const i = f.i;
        expl = f.kind === 'e'
          ? this.minimizeExpl(line, clue, expl, (l2) => { const d = lineDPFull(l2, clue); return d.total > 0 && d.fillWays[i] === 0; })
          : this.minimizeExpl(line, clue, expl, (l2) => { const l3 = l2.slice(); l3[i] = EMP; return lineDPtotal(l3, clue) === 0; });
      }
      const cref = this.addLemma([f.lit, ...expl.map(negLit)]);
      if (!this.enqueue(f.lit, cref)) return cref;
      line[f.i] = (f.lit & 1) === 0 ? FIL : EMP;
    }
    let sig2 = kind + idx + ':';
    for (let i = 0; i < L; i++) sig2 += line[i];
    this.lineSig.set(kind + idx, sig2);
    return -1;
  }
  // Greedy explanation minimization: drop positions whose removal keeps the property.
  minimizeExpl(line, clue, expl, holds) {
    if (expl.length <= 1 || expl.length > 48) return expl;
    let cur = expl.slice();
    let trials = 0;
    const maxTrials = expl.length > 24 ? 24 : 6;
    for (const t of expl) {
      if (cur.length <= 1 || trials >= maxTrials) break;
      const trial = cur.filter((x) => x !== t);
      const l2 = new Int8Array(line.length);
      for (const x of trial) l2[x] = line[x];
      this.dpCalls++; trials++;
      if (holds(l2)) cur = trial;
    }
    return cur;
  }
}

class Solver {
  constructor(puzzle, budget) {
    this.p = puzzle; this.W = puzzle.W; this.H = puzzle.H;
    this.budget = budget; this.work = 0; this.nodes = 0;
    this.best = null; this.bestUnknown = Infinity;
    this.cache = new Map();
    this.buf = new Int8Array(Math.max(this.W, this.H));
    this.seed = puzzleSeed(puzzle);
    this.rowCells = [];
    for (let y = 0; y < this.H; y++) { const a = new Int32Array(this.W); for (let x = 0; x < this.W; x++) a[x] = y * this.W + x; this.rowCells.push(a); }
    this.colCells = [];
    for (let x = 0; x < this.W; x++) { const a = new Int32Array(this.H); for (let y = 0; y < this.H; y++) a[y] = y * this.W + x; this.colCells.push(a); }
  }
  getRow(g, y, buf) { for (let x = 0; x < this.W; x++) buf[x] = g[y * this.W + x]; }
  getCol(g, x, buf) { for (let y = 0; y < this.H; y++) buf[y] = g[y * this.W + x]; }
  dpCost(L, k) { return L * (k + 1); }

  solveLine(kind, idx, lineArr) {
    const clue = kind === 'r' ? this.p.rows[idx] : this.p.cols[idx];
    const cost = this.dpCost(lineArr.length, clue.length);
    let key = kind + idx + ':';
    for (let i = 0; i < lineArr.length; i++) key += lineArr[i];
    let r = this.cache.get(key);
    if (r === undefined) {
      this.work += cost;
      r = lineDP(lineArr, clue);
      if (this.cache.size > 80000) this.cache.clear();
      this.cache.set(key, r);
    } else {
      this.work += Math.max(1, cost >> 4); // cache hits are cheap; discount keeps budgets time-true
    }
    return r;
  }

  propagate(g, dirtyRows, dirtyCols) {
    const { W, H } = this;
    const rowQ = [], colQ = [];
    const inRow = new Uint8Array(H), inCol = new Uint8Array(W);
    const pushRow = (y) => { if (!inRow[y]) { inRow[y] = 1; rowQ.push(y); } };
    const pushCol = (x) => { if (!inCol[x]) { inCol[x] = 1; colQ.push(x); } };
    if (dirtyRows) { for (const y of dirtyRows) pushRow(y); for (const x of dirtyCols) pushCol(x); }
    else { for (let y = 0; y < H; y++) pushRow(y); for (let x = 0; x < W; x++) pushCol(x); }
    const buf = this.buf;
    while (rowQ.length || colQ.length) {
      while (rowQ.length) {
        const y = rowQ.pop(); inRow[y] = 0;
        this.getRow(g, y, buf);
        let unk = 0; for (let x = 0; x < W; x++) if (buf[x] === UNK) unk++;
        if (unk === 0) continue;
        if (this.work >= this.budget) return 'budget';
        const r = this.solveLine('r', y, buf.subarray(0, W));
        if (!r) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (buf[x] !== UNK) continue;
          const nv = r.fillWays[x] > 0 && r.emptyWays[x] > 0 ? UNK : r.fillWays[x] > 0 ? FIL : EMP;
          if (nv !== UNK) { g[y * W + x] = nv; pushCol(x); }
        }
      }
      while (colQ.length) {
        const x = colQ.pop(); inCol[x] = 0;
        this.getCol(g, x, buf);
        let unk = 0; for (let y = 0; y < H; y++) if (buf[y] === UNK) unk++;
        if (unk === 0) continue;
        if (this.work >= this.budget) return 'budget';
        const r = this.solveLine('c', x, buf.subarray(0, H));
        if (!r) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (buf[y] !== UNK) continue;
          const nv = r.fillWays[y] > 0 && r.emptyWays[y] > 0 ? UNK : r.fillWays[y] > 0 ? FIL : EMP;
          if (nv !== UNK) { g[y * W + x] = nv; pushRow(y); }
        }
      }
    }
    let unk = 0; for (let i = 0; i < g.length; i++) if (g[i] === UNK) unk++;
    if (unk < this.bestUnknown) { this.bestUnknown = unk; this.best = g.slice(); }
    if (unk > 0) return 'stuck';
    return this.verify(g) ? 'solved' : 'contradiction';
  }

  verify(g) {
    const { W, H, p } = this;
    const clueOf = (cells) => { const o = []; let run = 0; for (const c of cells) { if (c === FIL) run++; else if (run) { o.push(run); run = 0; } } if (run) o.push(run); return o; };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    const buf = this.buf;
    for (let y = 0; y < H; y++) { this.getRow(g, y, buf); if (!same(clueOf(buf.subarray(0, W)), p.rows[y])) return false; }
    for (let x = 0; x < W; x++) { this.getCol(g, x, buf); if (!same(clueOf(buf.subarray(0, H)), p.cols[x])) return false; }
    return true;
  }

  countUnknowns(g) {
    const { W, H } = this;
    const rowU = new Int32Array(H), colU = new Int32Array(W);
    let total = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (g[y * W + x] === UNK) { rowU[y]++; colU[x]++; total++; }
    return { rowU, colU, total };
  }

  lineMarginal(g, kind, idx) {
    const buf = new Int8Array(Math.max(this.W, this.H));
    if (kind === 'r') { this.getRow(g, idx, buf); return this.solveLine('r', idx, buf.subarray(0, this.W)); }
    this.getCol(g, idx, buf); return this.solveLine('c', idx, buf.subarray(0, this.H));
  }

  // ----- belief propagation -----
  // mr/mc: log-odds messages row->cell / col->cell. prior: per-cell log-odds field (reinforcement
  // grows it toward current beliefs when gamma>0). Mutates mr/mc/prior. Returns 'ok'|'contradiction'|'budget'.
  runBP(g, mr, mc, rounds, damping, prior = null, gamma = 0) {
    const { W, H, p } = this;
    const wf = new Float64Array(Math.max(W, H)), we = new Float64Array(Math.max(W, H));
    const setWeights = (cells, msgOther, L) => {
      for (let i = 0; i < L; i++) {
        const c = cells[i];
        if (g[c] === FIL) { wf[i] = 1; we[i] = 0; }
        else if (g[c] === EMP) { wf[i] = 0; we[i] = 1; }
        else { const l = clamp(msgOther[c] + (prior ? prior[c] : 0), -9, 9); wf[i] = Math.min(1, Math.exp(l)); we[i] = Math.min(1, Math.exp(-l)); }
      }
    };
    for (let round = 0; round < rounds; round++) {
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        if (this.work >= this.budget) return 'budget';
        setWeights(this.rowCells[y], mc, W);
        this.work += 4 * this.dpCost(W, p.rows[y].length);
        const r = weightedDP(wf, we, p.rows[y], W);
        if (!r) return 'contradiction';
        for (let x = 0; x < W; x++) {
          const c = y * W + x;
          if (g[c] !== UNK) continue;
          const ratio = (r.F[x] / wf[x]) / (r.E[x] / we[x]);
          const nl = clamp(Math.log(Math.max(ratio, 1e-300)), -12, 12);
          const nv = damping * mr[c] + (1 - damping) * nl;
          maxChange = Math.max(maxChange, Math.abs(nv - mr[c])); mr[c] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        if (this.work >= this.budget) return 'budget';
        setWeights(this.colCells[x], mr, H);
        this.work += 4 * this.dpCost(H, p.cols[x].length);
        const r = weightedDP(wf, we, p.cols[x], H);
        if (!r) return 'contradiction';
        for (let y = 0; y < H; y++) {
          const c = y * W + x;
          if (g[c] !== UNK) continue;
          const ratio = (r.F[y] / wf[y]) / (r.E[y] / we[y]);
          const nl = clamp(Math.log(Math.max(ratio, 1e-300)), -12, 12);
          const nv = damping * mc[c] + (1 - damping) * nl;
          maxChange = Math.max(maxChange, Math.abs(nv - mc[c])); mc[c] = nv;
        }
      }
      if (prior && gamma > 0) {
        for (let c = 0; c < g.length; c++) {
          if (g[c] !== UNK) continue;
          prior[c] = clamp(prior[c] + gamma * (prior[c] + mr[c] + mc[c]), -6, 6);
        }
      }
      if (maxChange < 1e-4 && gamma === 0) break;
    }
    return 'ok';
  }

  // Line probing: enumerate placements of the most constrained line, propagate each,
  // fix cells all surviving placements agree on. Returns 'solved'|'contradiction'|'budget'|'stuck'.
  lineProbe(g, maxRounds) {
    const { W, H } = this;
    for (let round = 0; round < maxRounds; round++) {
      const { rowU, colU } = this.countUnknowns(g);
      const lines = [];
      for (let y = 0; y < H; y++) if (rowU[y] > 0) lines.push({ kind: 'r', idx: y, unk: rowU[y] });
      for (let x = 0; x < W; x++) if (colU[x] > 0) lines.push({ kind: 'c', idx: x, unk: colU[x] });
      lines.sort((a, b) => a.unk - b.unk || (a.kind < b.kind ? -1 : 1) || a.idx - b.idx);
      let bestLine = null, bestTotal = Infinity;
      for (const ln of lines.slice(0, 20)) {
        const m = this.lineMarginal(g, ln.kind, ln.idx);
        if (!m) return 'contradiction';
        if (m.total < bestTotal) { bestTotal = m.total; bestLine = ln; }
      }
      if (!bestLine || bestTotal > 160) return 'stuck';
      const buf = new Int8Array(Math.max(W, H));
      let lineArr, clue;
      if (bestLine.kind === 'r') { this.getRow(g, bestLine.idx, buf); lineArr = buf.slice(0, W); clue = this.p.rows[bestLine.idx]; }
      else { this.getCol(g, bestLine.idx, buf); lineArr = buf.slice(0, H); clue = this.p.cols[bestLine.idx]; }
      const placements = linePlacements(lineArr, clue, 161);
      if (placements.length === 0) return 'contradiction';
      if (placements.length > 160) return 'stuck';
      const survivors = [];
      for (const pl of placements) {
        if (this.work >= this.budget) return 'budget';
        this.work += 3000; // placement grid + agreement scan overhead
        const child = g.slice();
        const dr = new Set(), dc = new Set();
        for (let i = 0; i < pl.length; i++) {
          const cell = bestLine.kind === 'r' ? bestLine.idx * W + i : i * W + bestLine.idx;
          child[cell] = pl[i] ? FIL : EMP;
          dr.add((cell / W) | 0); dc.add(cell % W);
        }
        const st = this.propagate(child, dr, dc);
        if (st === 'solved') { g.set(child); return 'solved'; }
        if (st === 'budget') return 'budget';
        if (st === 'stuck') survivors.push(child);
      }
      if (survivors.length === 0) return 'contradiction';
      const dr = new Set(), dc = new Set();
      let changed = false;
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== UNK) continue;
        const v = survivors[0][i];
        if (v === UNK) continue;
        let agree = true;
        for (let s = 1; s < survivors.length; s++) if (survivors[s][i] !== v) { agree = false; break; }
        if (agree) { g[i] = v; changed = true; dr.add((i / W) | 0); dc.add(i % W); }
      }
      if (!changed) return 'stuck';
      const st = this.propagate(g, dr, dc);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // BP-guided search with backtracking: BP beliefs choose a batch of confident cells;
  // the batch is applied cell by cell with backtracking (favored value first), exact
  // propagation after each fix. When few unknowns remain, exact probing+DFS finishes.
  searchBP(g, dirtyRows, dirtyCols, mr, mc, prior, depth, params) {
    const { W } = this;
    if (this.work >= this.budget) return null;
    // Node overhead (belief arrays, candidate sort, BP refresh transcendentals) is not
    // in the DP charges; charge it so work budgets stay time-true at small batch caps.
    this.work += 40000;
    const st = this.propagate(g, dirtyRows, dirtyCols);
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    const { total: unk } = this.countUnknowns(g);
    const beliefs = new Float64Array(g.length);
    for (let c = 0; c < g.length; c++) beliefs[c] = prior[c] + mr[c] + mc[c];
    if (unk <= 170) {
      // Exact finish with a sub-budget so one doomed subtree cannot eat the whole phase.
      const savedBudget = this.budget;
      this.budget = Math.min(savedBudget, this.work + (unk <= 80 ? 60000000 : 30000000));
      const g1 = g.slice();
      const pr = this.probe(g1, 40);
      let r = null;
      if (pr === 'solved') r = g1;
      else if (pr === 'stuck') {
        this.nodes = 0;
        r = this.dfs(g1, new Set(), new Set(), 0, 12000, null, { maxDepth: 10, passes: 3 }, beliefs);
      }
      this.budget = savedBudget;
      return r;
    }
    if (unk <= 1400) {
      // Line probing: placement-level consistency on the most constrained line.
      const lp = this.lineProbe(g, 5);
      if (lp === 'solved') return g;
      if (lp !== 'stuck') return null;
      const afterLp = this.countUnknowns(g).total;
      if (afterLp <= 170) return this.searchBP(g, new Set(), new Set(), mr, mc, prior, depth, params);
    }
    if (unk <= 1600) {
      // Mid-game probing: singleton consistency cuts batch thrash before BP decimation.
      const pr = unk <= 450 ? this.probe(g, 3) : this.probe(g, 2, 140);
      if (pr === 'solved') return g;
      if (pr !== 'stuck') return null;
      const after = this.countUnknowns(g).total;
      if (after <= 170) return this.searchBP(g, new Set(), new Set(), mr, mc, prior, depth, params);
    }
    const mr2 = mr.slice(), mc2 = mc.slice(), prior2 = prior.slice();
    const bp = this.runBP(g, mr2, mc2, depth === 0 ? 35 : 14, 0.3, prior2, 0);
    if (bp !== 'ok') return null;
    const cand = [];
    for (let c = 0; c < g.length; c++) {
      if (g[c] !== UNK) continue;
      const b = prior2[c] + mr2[c] + mc2[c] + (params.noise > 0 ? (params.rng() * 2 - 1) * params.noise : 0);
      // Rank by message agreement (prior excluded: it is artificial reinforcement).
      cand.push({ c, b, conf: Math.abs(mr2[c] + mc2[c]) });
    }
    cand.sort((a, b2) => b2.conf - a.conf || a.c - b2.c);
    let batch = cand.filter((x) => x.conf > params.threshold).slice(0, params.batchCap);
    if (batch.length === 0) batch = cand.slice(0, Math.min(12, cand.length));
    return this.applyBatch(g, mr2, mc2, prior2, batch, 0, depth, params);
  }

  applyBatch(g, mr, mc, prior, batch, i, depth, params) {
    const { W } = this;
    if (this.work >= this.budget) return null;
    if (i >= batch.length) return this.searchBP(g, new Set(), new Set(), mr, mc, prior, depth + 1, params);
    const { c, b } = batch[i];
    if (g[c] !== UNK) return this.applyBatch(g, mr, mc, prior, batch, i + 1, depth, params);
    const favored = b >= 0 ? FIL : EMP;
    for (const v of [favored, favored === FIL ? EMP : FIL]) {
      const child = g.slice();
      child[c] = v;
      const dr = new Set([(c / W) | 0]), dc = new Set([c % W]);
      const st = this.propagate(child, dr, dc);
      if (st === 'solved') return child;
      if (st === 'stuck') {
        const r = this.applyBatch(child, mr, mc, prior, batch, i + 1, depth, params);
        if (r) return r;
      }
      if (this.work >= this.budget) return null;
    }
    return null;
  }

  // ----- probing + DFS -----
  trial(g, cell, value) {
    const t = g.slice(); t[cell] = value;
    const dr = new Set([(cell / this.W) | 0]), dc = new Set([cell % this.W]);
    const status = this.propagate(t, dr, dc);
    return { status, grid: t };
  }

  probe(g, maxPasses, cap) {
    const { W } = this;
    for (let pass = 0; pass < maxPasses; pass++) {
      const { rowU, colU } = this.countUnknowns(g);
      const cells = [];
      for (let i = 0; i < g.length; i++) {
        if (g[i] !== UNK) continue;
        const y = (i / W) | 0, x = i % W;
        cells.push({ cell: i, key: Math.min(rowU[y], colU[x]) });
      }
      cells.sort((a, b) => a.key - b.key || a.cell - b.cell);
      if (cap && cells.length > cap) cells.length = cap;
      let moved = false;
      for (const { cell } of cells) {
        if (g[cell] !== UNK) continue;
        if (this.work >= this.budget) return 'budget';
        this.work += 3000; // trial grids + agreement scan overhead, not in DP charges
        const a = this.trial(g, cell, FIL);
        if (a.status === 'solved') { g.set(a.grid); return 'solved'; }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(g, cell, EMP);
        if (b.status === 'budget') return 'budget';
        if (b.status === 'solved' && a.status === 'contradiction') { g.set(b.grid); return 'solved'; }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') { g.set(b.grid); moved = true; }
        else if (b.status === 'contradiction') { g.set(a.grid); moved = true; }
        else {
          const dr = new Set(), dc = new Set();
          let changed = false;
          for (let i = 0; i < g.length; i++) {
            if (g[i] === UNK && a.grid[i] !== UNK && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; dr.add((i / W) | 0); dc.add(i % W); }
          }
          if (changed) {
            moved = true;
            const st = this.propagate(g, dr, dc);
            if (st !== 'stuck') return st;
          }
        }
      }
      if (!moved) return 'stuck';
    }
    return 'stuck';
  }

  chooseBranch(g, beliefs, rng, lookahead) {
    const { W, H } = this;
    const { rowU, colU } = this.countUnknowns(g);
    const lines = [];
    for (let y = 0; y < H; y++) if (rowU[y] > 0) lines.push({ kind: 'r', idx: y, unk: rowU[y] });
    for (let x = 0; x < W; x++) if (colU[x] > 0) lines.push({ kind: 'c', idx: x, unk: colU[x] });
    lines.sort((a, b) => a.unk - b.unk || (a.kind < b.kind ? -1 : 1) || a.idx - b.idx);
    const cand = lines.slice(0, 12);
    let bestLine = null, bestWays = Infinity;
    const margCache = new Map();
    const getMarg = (kind, idx) => {
      const key = kind + idx;
      if (!margCache.has(key)) margCache.set(key, this.lineMarginal(g, kind, idx));
      return margCache.get(key);
    };
    for (const ln of cand) {
      const m = getMarg(ln.kind, ln.idx);
      if (!m) continue;
      if (m.total < bestWays) { bestWays = m.total; bestLine = ln; }
    }
    if (bestLine && bestWays <= 48) {
      const buf = new Int8Array(Math.max(W, H));
      let lineArr, clue;
      if (bestLine.kind === 'r') { this.getRow(g, bestLine.idx, buf); lineArr = buf.slice(0, W); clue = this.p.rows[bestLine.idx]; }
      else { this.getCol(g, bestLine.idx, buf); lineArr = buf.slice(0, H); clue = this.p.cols[bestLine.idx]; }
      const placements = linePlacements(lineArr, clue, 64);
      if (placements.length >= 2 && placements.length <= 48) {
        const scored = placements.map((pl) => {
          let score = 0;
          for (let i = 0; i < pl.length; i++) {
            if (lineArr[i] !== UNK) continue;
            const cell = bestLine.kind === 'r' ? bestLine.idx * W + i : i * W + bestLine.idx;
            const b = beliefs ? clamp(beliefs[cell], -9, 9) : 0;
            score += pl[i] ? b : -b;
          }
          return { pl, score: score + (rng ? (rng() * 2 - 1) * 3 : 0) };
        });
        scored.sort((a, b) => b.score - a.score);
        return { type: 'line', kind: bestLine.kind, idx: bestLine.idx, placements: scored.map((s) => s.pl) };
      }
    }
    let bestCell = -1, bestScore = Infinity, bestFirst = FIL;
    const seen = new Set();
    const candCells = [];
    for (const ln of cand) {
      const m = getMarg(ln.kind, ln.idx);
      if (!m) continue;
      const len = ln.kind === 'r' ? W : H;
      for (let i = 0; i < len; i++) {
        const cell = ln.kind === 'r' ? ln.idx * W + i : i * W + ln.idx;
        if (g[cell] !== UNK || seen.has(cell)) continue;
        seen.add(cell);
        let pf;
        if (beliefs) pf = 1 / (1 + Math.exp(-clamp(beliefs[cell], -12, 12)));
        else {
          const fw = m.fillWays[i], ew = m.emptyWays[i];
          pf = (fw + 1) / (fw + ew + 2);
        }
        const score = Math.abs(pf - 0.5) + (rng ? rng() * 0.35 : 0);
        candCells.push({ cell, score, first: pf >= 0.5 ? FIL : EMP });
        if (score < bestScore) { bestScore = score; bestCell = cell; bestFirst = pf >= 0.5 ? FIL : EMP; }
      }
    }
    if (lookahead && candCells.length > 1 && this.work < this.budget) {
      // Trial the top candidates: branch on the cell whose weaker side settles the most.
      candCells.sort((a, b) => a.score - b.score || a.cell - b.cell);
      const unk0 = this.countUnknowns(g).total;
      let laCell = -1, laScore = -1, laFirst = FIL;
      for (const { cell, first } of candCells.slice(0, 10)) {
        const a = this.trial(g, cell, FIL);
        if (a.status === 'budget') break;
        const b = this.trial(g, cell, EMP);
        if (b.status === 'budget') break;
        if (a.status === 'contradiction' && b.status === 'contradiction') return { type: 'cell', cell, first };
        if (a.status === 'contradiction') return { type: 'cell', cell, first: EMP };
        if (b.status === 'contradiction') return { type: 'cell', cell, first: FIL };
        const fa = unk0 - this.countUnknowns(a.grid).total;
        const fb = unk0 - this.countUnknowns(b.grid).total;
        const score = Math.min(fa, fb) * 4 + Math.max(fa, fb);
        if (score > laScore) { laScore = score; laCell = cell; laFirst = first; }
      }
      if (laCell >= 0) return { type: 'cell', cell: laCell, first: laFirst };
    }
    if (bestCell < 0) for (let i = 0; i < g.length; i++) if (g[i] === UNK) { bestCell = i; break; }
    return { type: 'cell', cell: bestCell, first: bestFirst };
  }

  dfs(g, dirtyRows, dirtyCols, depth, nodeLimit, rng, probeCfg, beliefs) {
    if (this.work >= this.budget || this.nodes > nodeLimit) return null;
    this.nodes++;
    let st = this.propagate(g, dirtyRows, dirtyCols);
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    if (probeCfg && depth <= probeCfg.maxDepth) {
      const pr = this.probe(g, probeCfg.passes);
      if (pr === 'solved') return g;
      if (pr !== 'stuck') return null;
      if (this.work >= this.budget || this.nodes > nodeLimit) return null;
    }
    const br = this.chooseBranch(g, beliefs, rng, depth <= 8);
    if (br.type === 'line') {
      for (const pl of br.placements) {
        const child = g.slice();
        const dr = new Set(), dc = new Set();
        for (let i = 0; i < pl.length; i++) {
          const cell = br.kind === 'r' ? br.idx * this.W + i : i * this.W + br.idx;
          child[cell] = pl[i] ? FIL : EMP;
          dr.add((cell / this.W) | 0); dc.add(cell % this.W);
        }
        const r = this.dfs(child, dr, dc, depth + 1, nodeLimit, rng, probeCfg, beliefs);
        if (r) return r;
        if (this.work >= this.budget || this.nodes > nodeLimit) return null;
      }
      return null;
    }
    let order = br.first === FIL ? [FIL, EMP] : [EMP, FIL];
    if (rng && rng() < 0.25) order = [order[1], order[0]];
    for (const v of order) {
      const child = g.slice(); child[br.cell] = v;
      const dr = new Set([(br.cell / this.W) | 0]), dc = new Set([br.cell % this.W]);
      const r = this.dfs(child, dr, dc, depth + 1, nodeLimit, rng, probeCfg, beliefs);
      if (r) return r;
      if (this.work >= this.budget || this.nodes > nodeLimit) return null;
    }
    return null;
  }

  // ----- local search on a full assignment -----
  lineCost01(g01, kind, idx) {
    const { W, H, p } = this;
    if (!this.costCache) this.costCache = new Map();
    const line = new Int8Array(Math.max(W, H));
    let clue, L;
    if (kind === 'r') { for (let x = 0; x < W; x++) line[x] = g01[idx * W + x]; clue = p.rows[idx]; L = W; }
    else { for (let y = 0; y < H; y++) line[y] = g01[y * W + idx]; clue = p.cols[idx]; L = H; }
    const cost = 3 * this.dpCost(L, clue.length);
    let key = kind + idx + ':';
    for (let i = 0; i < L; i++) key += line[i];
    let r = this.costCache.get(key);
    if (r === undefined) {
      this.work += cost;
      r = minFlipLine(line, clue, L);
      if (this.costCache.size > 60000) this.costCache.clear();
      this.costCache.set(key, r);
    } else {
      this.work += Math.max(1, cost >> 4);
    }
    return r;
  }

  localSearch(g01, rng, maxFlips) {
    const { W, H } = this;
    const g = g01.slice();
    const rowCost = new Int32Array(H), colCost = new Int32Array(W);
    let total = 0;
    const refreshLine = (kind, idx) => {
      const cst = this.lineCost01(g, kind, idx).cost;
      if (kind === 'r') { total += cst - rowCost[idx]; rowCost[idx] = cst; }
      else { total += cst - colCost[idx]; colCost[idx] = cst; }
    };
    for (let y = 0; y < H; y++) { rowCost[y] = this.lineCost01(g, 'r', y).cost; total += rowCost[y]; }
    for (let x = 0; x < W; x++) { colCost[x] = this.lineCost01(g, 'c', x).cost; total += colCost[x]; }
    let bestTotal = total, best = g.slice();
    let stall = 0;
    const flipCell = (c) => {
      g[c] ^= 1;
      refreshLine('r', (c / W) | 0);
      refreshLine('c', c % W);
    };
    for (let move = 0; move < maxFlips && total > 0; move++) {
      if (this.work >= this.budget) break;
      const violated = [];
      for (let y = 0; y < H; y++) if (rowCost[y] > 0) violated.push(['r', y]);
      for (let x = 0; x < W; x++) if (colCost[x] > 0) violated.push(['c', x]);
      if (violated.length === 0) break;
      const [kind, idx] = violated[(rng() * violated.length) | 0];
      const { placement, flipGain } = this.lineCost01(g, kind, idx);
      const L = kind === 'r' ? W : H;
      const repairCells = [];
      for (let i = 0; i < L; i++) {
        const c = kind === 'r' ? idx * W + i : i * W + idx;
        if (placement[i] !== g[c]) repairCells.push(c);
      }
      if (repairCells.length === 0) continue;
      if (rng() < 0.3) {
        // Line repair: apply the min-flip placement to the whole line.
        for (const c of repairCells) flipCell(c);
      } else {
        // Candidate flips: cells whose flip can improve (or hold) this line, per flipGain.
        let cells = [];
        for (let i = 0; i < L; i++) if (flipGain[i] > 0) cells.push(kind === 'r' ? idx * W + i : i * W + idx);
        if (cells.length === 0) for (let i = 0; i < L; i++) if (flipGain[i] === 0) cells.push(kind === 'r' ? idx * W + i : i * W + idx);
        if (cells.length === 0) cells = repairCells;
        // Best single flip: exact delta = -(flipGain of this line + flipGain of perpendicular line).
        let bestDelta = Infinity, bestCells = [];
        for (const c of cells) {
          const y = (c / W) | 0, x = c % W;
          const pos = kind === 'r' ? x : y;
          const perp = kind === 'r' ? this.lineCost01(g, 'c', x) : this.lineCost01(g, 'r', y);
          const perpGain = perp.flipGain[kind === 'r' ? y : x];
          const delta = -(flipGain[pos] + perpGain);
          if (delta < bestDelta) { bestDelta = delta; bestCells = [c]; }
          else if (delta === bestDelta) bestCells.push(c);
          if (this.work >= this.budget) break;
        }
        // WalkSAT-style random walk when no improving flip exists.
        if (bestDelta > 0 && rng() < 0.25) flipCell(cells[(rng() * cells.length) | 0]);
        else flipCell(bestCells[(rng() * bestCells.length) | 0]);
      }
      if (total < bestTotal) { bestTotal = total; best = g.slice(); stall = 0; }
      else if (++stall > 250) {
        g.set(best);
        total = 0;
        for (let y = 0; y < H; y++) { rowCost[y] = this.lineCost01(g, 'r', y).cost; total += rowCost[y]; }
        for (let x = 0; x < W; x++) { colCost[x] = this.lineCost01(g, 'c', x).cost; total += colCost[x]; }
        const pert = 3 + ((rng() * 8) | 0);
        for (let i = 0; i < pert; i++) flipCell((rng() * g.length) | 0);
        stall = 0;
      }
    }
    if (bestTotal === 0) {
      const out = new Int8Array(g.length);
      for (let i = 0; i < g.length; i++) out[i] = best[i] ? FIL : EMP;
      return this.verify(out) ? out : null;
    }
    return null;
  }

  // Sample one placement of a line with probability proportional to prod of cell weights.
  samplePlacement(wf, we, clue, L, rng) {
    const k = clue.length;
    const A = scA, B = scB, C = scC;
    scPw[0] = 1; scZc[0] = 0;
    for (let i = 0; i < L; i++) { scPw[i + 1] = scPw[i] * (wf[i] === 0 ? 1 : wf[i]); scZc[i + 1] = scZc[i] + (wf[i] === 0 ? 1 : 0); }
    const prodF = (a, b) => (scZc[b] - scZc[a] > 0 ? 0 : scPw[b] / scPw[a]);
    const prodE = (a, b) => { let v = 1; for (let i = a; i < b; i++) v *= we[i]; return v; };
    C[k * SW + L] = 1;
    for (let i = L - 1; i >= 0; i--) C[k * SW + i] = we[i] * C[k * SW + i + 1];
    for (let m = k - 1; m >= 0; m--) {
      const len = clue[m], mW = m * SW, nW = (m + 1) * SW;
      C[mW + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = we[i] * C[mW + i + 1];
        const e = i + len;
        if (e <= L) {
          const pf = prodF(i, e);
          if (pf > 0) v += pf * (e === L ? (m + 1 === k ? 1 : 0) : we[e] * C[nW + e + 1]);
        }
        C[mW + i] = v;
      }
    }
    const placement = new Int8Array(L);
    let pos = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const weights = [];
      let totalW = 0;
      for (let s = pos; s + len <= L; s++) {
        const pf = prodF(s, s + len);
        if (pf === 0) { weights.push(0); continue; }
        const e = s + len;
        const right = e === L ? (j + 1 === k ? 1 : 0) : we[e] * C[(j + 1) * SW + e + 1];
        const w = prodE(pos, s) * pf * right;
        weights.push(w); totalW += w;
      }
      if (!(totalW > 0)) return null;
      let pick = rng() * totalW, s = pos;
      for (let i = 0; i < weights.length; i++) { pick -= weights[i]; if (pick <= 0) { s = pos + i; break; } s = pos + i; }
      for (let i = s; i < s + len; i++) placement[i] = 1;
      pos = s + len + 1;
      if (pos > L) break;
    }
    return placement;
  }

  // Gibbs/annealing over line placements, fields from root BP messages. Deterministic (seeded).
  anneal(rng, sweeps) {
    const { W, H, p } = this;
    const g = new Int8Array(W * H);
    for (let c = 0; c < g.length; c++) g[c] = this.beliefs[c] >= 0 ? 1 : 0;
    const wf = new Float64Array(Math.max(W, H)), we = new Float64Array(Math.max(W, H));
    const totalCost = () => {
      let t = 0;
      for (let y = 0; y < H; y++) t += this.lineCost01(g, 'r', y).cost;
      for (let x = 0; x < W; x++) t += this.lineCost01(g, 'c', x).cost;
      return t;
    };
    let bestCost = totalCost(), best = g.slice();
    if (bestCost === 0) { const out = new Int8Array(g.length); for (let i = 0; i < g.length; i++) out[i] = g[i] ? FIL : EMP; return this.verify(out) ? out : null; }
    for (let sweep = 0; sweep < sweeps; sweep++) {
      if (this.work >= this.budget) break;
      const beta = 1 + 2.5 * (sweep / Math.max(1, sweeps - 1));
      // Rows sampled with column-message fields; columns with row-message fields.
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const l = clamp(beta * this.mc0[y * W + x], -9, 9); wf[x] = Math.min(1, Math.exp(l)); we[x] = Math.min(1, Math.exp(-l)); }
        this.work += 4 * this.dpCost(W, p.rows[y].length);
        const pl = this.samplePlacement(wf, we, p.rows[y], W, rng);
        if (pl) for (let x = 0; x < W; x++) g[y * W + x] = pl[x];
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const l = clamp(beta * this.mr0[y * W + x], -9, 9); wf[y] = Math.min(1, Math.exp(l)); we[y] = Math.min(1, Math.exp(-l)); }
        this.work += 4 * this.dpCost(H, p.cols[x].length);
        const pl = this.samplePlacement(wf, we, p.cols[x], H, rng);
        if (pl) for (let y = 0; y < H; y++) g[y * W + x] = pl[y];
      }
      const cst = totalCost();
      if (cst < bestCost) { bestCost = cst; best = g.slice(); }
      if (cst === 0) break;
    }
    if (bestCost === 0) {
      const out = new Int8Array(g.length);
      for (let i = 0; i < g.length; i++) out[i] = best[i] ? FIL : EMP;
      return this.verify(out) ? out : null;
    }
    // Polish the best sampled grid with local search.
    const r = this.localSearch(best, rng, 20000);
    return r;
  }

  // BP decimation with reinforcement (no backtracking): fix confident cells in batches,
  // reinforce priors toward current beliefs each round. Restarts come from BP-init noise.
  decimate(gamma, noiseSeed, batchCap) {
    const { W, H } = this;
    const g = this.g0.slice();
    const mr = new Float64Array(W * H), mc = new Float64Array(W * H), prior = new Float64Array(W * H);
    if (noiseSeed) {
      const rng = mulberry32(noiseSeed);
      for (let c = 0; c < g.length; c++) { mr[c] = (rng() * 2 - 1) * 0.7; mc[c] = (rng() * 2 - 1) * 0.7; }
    }
    for (let round = 0; round < 80; round++) {
      if (this.work >= this.budget) return null;
      const bp = this.runBP(g, mr, mc, 16, 0.3, prior, gamma);
      if (bp !== 'ok') return null;
      const cand = [];
      for (let c = 0; c < g.length; c++) {
        if (g[c] !== UNK) continue;
        cand.push({ c, b: prior[c] + mr[c] + mc[c], conf: Math.abs(mr[c] + mc[c]) });
      }
      if (cand.length === 0) return this.verify(g) ? g : null;
      cand.sort((a, b2) => b2.conf - a.conf || a.c - b2.c);
      const batch = cand.slice(0, Math.min(batchCap, cand.length));
      const dr = new Set(), dc = new Set();
      for (const { c, b } of batch) { g[c] = b >= 0 ? FIL : EMP; dr.add((c / W) | 0); dc.add(c % W); }
      const st = this.propagate(g, dr, dc);
      if (st === 'solved') return g;
      if (st !== 'stuck') return null;
      const unk = this.countUnknowns(g).total;
      if (unk <= 200) {
        const r = this.exactFinish(g);
        if (r) return r;
        return null;
      }
      if (unk <= 900) {
        const pr = this.probe(g, 2, 120);
        if (pr === 'solved') return g;
        if (pr !== 'stuck') return null;
        if (this.countUnknowns(g).total <= 200) {
          const r = this.exactFinish(g);
          if (r) return r;
          return null;
        }
      }
    }
    return null;
  }

  // DFS branching on BP-contested cells (row/col messages disagree), BP refreshed per node.
  dfsBP(g, mr, mc, prior, depth, nodeBudget, rng) {
    if (this.work >= this.budget || this.nodes > nodeBudget) return null;
    this.nodes++;
    const st = this.propagate(g, null, null);
    if (st === 'solved') return g;
    if (st !== 'stuck') return null;
    const unk = this.countUnknowns(g).total;
    if (unk <= 200) {
      const r = this.exactFinish(g);
      if (r) return r;
      if (this.work >= this.budget) return null;
    }
    if (unk <= 1200) {
      const pr = this.probe(g, 2, 100);
      if (pr === 'solved') return g;
      if (pr !== 'stuck') return null;
      if (this.countUnknowns(g).total <= 200) {
        const r = this.exactFinish(g);
        if (r) return r;
        if (this.work >= this.budget || this.nodes > nodeBudget) return null;
      }
    }
    const mr2 = mr.slice(), mc2 = mc.slice(), prior2 = prior.slice();
    const bp = this.runBP(g, mr2, mc2, depth === 0 ? 30 : 7, 0.3, prior2, 0);
    if (bp !== 'ok') return null;
    // Branch cell: prefer message disagreement (mr*mc<0) with smallest |mr+mc|; else most uncertain.
    let bestCell = -1, bestScore = Infinity, bestFirst = FIL;
    for (let c = 0; c < g.length; c++) {
      if (g[c] !== UNK) continue;
      const sum = mr2[c] + mc2[c];
      const disagree = mr2[c] * mc2[c] < 0;
      const score = (disagree ? 0 : 1000) + Math.abs(sum) + (rng ? rng() * 0.4 : 0);
      if (score < bestScore) { bestScore = score; bestCell = c; bestFirst = sum >= 0 ? FIL : EMP; }
    }
    if (bestCell < 0) return null;
    let order = bestFirst === FIL ? [FIL, EMP] : [EMP, FIL];
    if (rng && rng() < 0.2) order = [order[1], order[0]];
    for (const v of order) {
      const child = g.slice(); child[bestCell] = v;
      const r = this.dfsBP(child, mr2, mc2, prior2, depth + 1, nodeBudget, rng);
      if (r) return r;
      if (this.work >= this.budget || this.nodes > nodeBudget) return null;
    }
    return null;
  }

  // Agreement decimation: fix only cells whose row and column messages agree in sign
  // and are both strong; contested cells stay free for the exact finish.
  decimateAgree(noiseSeed, minMsg) {
    const { W, H } = this;
    const g = this.g0.slice();
    const mr = new Float64Array(W * H), mc = new Float64Array(W * H), prior = new Float64Array(W * H);
    if (noiseSeed) {
      const rng = mulberry32(noiseSeed);
      for (let c = 0; c < g.length; c++) { mr[c] = (rng() * 2 - 1) * 0.7; mc[c] = (rng() * 2 - 1) * 0.7; }
    }
    for (let round = 0; round < 60; round++) {
      if (this.work >= this.budget) return null;
      const bp = this.runBP(g, mr, mc, 18, 0.35, prior, 0);
      if (bp !== 'ok') return null;
      const dr = new Set(), dc = new Set();
      let fixed = 0;
      for (let c = 0; c < g.length; c++) {
        if (g[c] !== UNK) continue;
        const a = mr[c], b = mc[c];
        if (a * b > 0 && Math.min(Math.abs(a), Math.abs(b)) >= minMsg) {
          g[c] = a + b >= 0 ? FIL : EMP; fixed++;
          dr.add((c / W) | 0); dc.add(c % W);
        }
      }
      if (fixed === 0) break;
      const st = this.propagate(g, dr, dc);
      if (st === 'solved') return g;
      if (st !== 'stuck') return null;
      const unk = this.countUnknowns(g).total;
      if (unk <= 260) {
        const r = this.exactFinish(g);
        if (r) return r;
        return null;
      }
    }
    const unk = this.countUnknowns(g).total;
    if (unk <= 700) {
      const r = this.exactFinish(g);
      if (r) return r;
    }
    return null;
  }

  exactFinish(gStart) {
    const g1 = gStart.slice();
    const unkStart = this.countUnknowns(g1).total;
    const pr = unkStart > 600 ? this.probe(g1, 3, 300) : this.probe(g1, 40);
    if (pr === 'solved') return g1;
    if (pr !== 'stuck') return null;
    const probeCfg = { maxDepth: 12, passes: 4 };
    const limits = [300, 1000, 3000, 10000, 30000, Infinity];
    for (let a = 0; a < limits.length; a++) {
      if (this.work >= this.budget) break;
      this.nodes = 0;
      const rng = a === 0 ? null : mulberry32((this.seed ^ Math.imul(a + 7, 40503)) >>> 0);
      const r = this.dfs(g1.slice(), new Set(), new Set(), 0, limits[a], rng, probeCfg, this.bpOk ? this.beliefs : null);
      if (r) return r;
    }
    return null;
  }

  localSearchStarts() {
    const { W, H } = this;
    const starts = [];
    // Best partial filled by beliefs first: usually the closest to a solution.
    if (this.best) {
      const s3 = new Int8Array(W * H);
      for (let c = 0; c < s3.length; c++) s3[c] = this.best[c] === FIL ? 1 : this.best[c] === EMP ? 0 : this.bpOk && this.beliefs[c] >= 0 ? 1 : 0;
      starts.push(s3);
    }
    if (this.bpOk) {
      const s1 = new Int8Array(W * H);
      for (let c = 0; c < s1.length; c++) s1[c] = this.beliefs[c] >= 0 ? 1 : 0;
      starts.push(s1);
    }
    return starts;
  }

  runLocalSearches(seedBase, maxFlips) {
    const starts = this.localSearchStarts();
    // Belief-sampled diverse starts.
    if (this.bpOk) {
      for (let k = 0; k < 2; k++) {
        const rngS = mulberry32((this.seed ^ Math.imul(seedBase + k, 3266489917)) >>> 0);
        const s = new Int8Array(this.W * this.H);
        for (let c = 0; c < s.length; c++) {
          const pf = 1 / (1 + Math.exp(-clamp(this.beliefs[c], -12, 12)));
          s[c] = rngS() < pf ? 1 : 0;
        }
        starts.push(s);
      }
    }
    const totalBudget = this.budget;
    for (let a = 0; a < starts.length; a++) {
      if (this.work >= totalBudget) break;
      // Split remaining budget evenly across remaining starts so one start cannot starve the rest.
      this.budget = Math.min(totalBudget, this.work + Math.ceil((totalBudget - this.work) / (starts.length - a)));
      const rng = mulberry32((this.seed ^ Math.imul(seedBase + a + 13, 2246822519)) >>> 0);
      const r = this.localSearch(starts[a], rng, maxFlips);
      if (r) { this.budget = totalBudget; return r; }
    }
    this.budget = totalBudget;
    return null;
  }

  solve() {
    const { W, H } = this;
    const totalBudget = this.budget;
    const g0 = new Int8Array(W * H);
    const st = this.propagate(g0, null, null);
    this.g0 = g0;
    if (st === 'solved') return g0;
    if (st === 'contradiction') return g0;
    const { total: unk0 } = this.countUnknowns(g0);
    // BP beliefs at root with reinforcement (used for ordering and local-search starts).
    this.mr0 = new Float64Array(W * H); this.mc0 = new Float64Array(W * H); this.prior0 = new Float64Array(W * H);
    this.bpOk = this.runBP(g0, this.mr0, this.mc0, 35, 0.3, this.prior0, 0) === 'ok';
    this.beliefs = new Float64Array(W * H);
    if (this.bpOk) for (let c = 0; c < this.beliefs.length; c++) this.beliefs[c] = this.prior0[c] + this.mr0[c] + this.mc0[c];
    if (unk0 <= 170) {
      const r = this.exactFinish(g0);
      if (r) return r;
    } else {
      // Phase A: BP-guided backtracking search. Large puzzles split the phase between
      // the narrow-batch and wide-batch parameter sets (each cracks a different subset
      // of hard instances) and get 90% of the budget: the deep stage would rerun these
      // same deterministic searches, so depth now is not duplicated work.
      const large = W * H > 2600;
      this.budget = Math.min(totalBudget, this.work + Math.floor(totalBudget * (large ? 0.5 : 0.64)));
      const params = { batchCap: 40, threshold: 4.5, noise: 0, rng: mulberry32(this.seed) };
      this.bestUnknown = Infinity;
      const rA = this.searchBP(g0.slice(), new Set(), new Set(), this.mr0, this.mc0, this.prior0, 0, params);
      this.bu40 = this.bestUnknown; const best40 = this.best;
      if (rA) return rA;
      if (large) {
        this.budget = Math.min(totalBudget, this.work + Math.floor(totalBudget * 0.5));
        const params2 = { batchCap: 150, threshold: 5.5, noise: 0, rng: mulberry32(this.seed) };
        this.bestUnknown = Infinity;
        const rA2 = this.searchBP(g0.slice(), new Set(), new Set(), this.mr0, this.mc0, this.prior0, 0, params2);
        this.bu150 = this.bestUnknown;
        if (this.bu150 >= this.bu40) { this.bestUnknown = this.bu40; this.best = best40; }
        if (rA2) return rA2;
      }
      // Large puzzles: stop pass 1 here. The deep stage reruns this same search with a
      // far larger budget, and pass 2 runs the other phases; spending the rest of the
      // pass-1 budget now only shrinks the pool those stages share.
      if (W * H > 2600) return this.best ?? g0;
      // Phase B: probing + DFS from root (next 10%).
      this.budget = Math.min(totalBudget, this.work + Math.floor(totalBudget * 0.10));
      const rB = this.exactFinish(g0);
      if (rB) return rB;
      // Phase B2: CDCL SAT (next 10%).
      const rS = this.satSolve(Math.floor(totalBudget * 0.10));
      if (rS) return rS;
    }
    // Phase C: local search restarts (rest of budget).
    this.budget = totalBudget;
    const rC = this.runLocalSearches(0, 30000);
    if (rC) return rC;
    return this.best ?? g0;
  }

  // Theory-CDCL SAT phase. Work is charged per conflict and per DP call (deterministic).
  satSolve(workShare) {
    if (!this.sat) this.sat = new TheorySolver(this.p, this.bpOk ? this.beliefs : null);
    const CHARGE = 120000;
    const maxConflicts = Math.max(0, Math.floor(workShare / CHARGE));
    if (maxConflicts === 0) return null;
    const before = this.sat.conflicts;
    const res = this.sat.search(maxConflicts);
    this.work += (this.sat.conflicts - before) * CHARGE;
    if (res === true) {
      const g = new Int8Array(this.W * this.H);
      for (let c = 0; c < g.length; c++) g[c] = this.sat.assigns[c + 1] > 0 ? FIL : EMP;
      return this.verify(g) ? g : null;
    }
    return null;
  }

  // One deep plain searchBP attempt (deterministic path; depth is what matters).
  deepSearchBP(amount, batchCap = 40, threshold = 4.5) {
    this.budget = this.work + amount;
    const params = { batchCap, threshold, noise: 0, rng: mulberry32(this.seed) };
    return this.searchBP(this.g0.slice(), new Set(), new Set(), this.mr0, this.mc0, this.prior0, 0, params);
  }

  // Deep searchBP from a noise-perturbed BP fixed point. The plain BP fixed point
  // can trap the search on hard instances; perturbing the messages by +-0.6 breaks
  // the trap, and different perturbation seeds crack different instances.
  // Survey-propagation root messages: warning probabilities per line/cell,
  // converted to log-odds messages for searchBP. SP polarization stays strong
  // on weak-propagation instances where BP beliefs wash out. The weighted DP
  // below intentionally mirrors the reference implementation's arithmetic
  // order: SP iteration is chaotic near its fixed point, so floating-point
  // summation order changes which basin the messages land in.
  spLineWeights(clueRaw, wF, wE, fixed, wFill, wEmpty) {
    const L = wF.length;
    const k = clueRaw.length === 1 && clueRaw[0] === 0 ? 0 : clueRaw.length;
    const clue = clueRaw;
    const maxRun = k ? Math.max(...clue) : 0;
    const S = (k + 1) * (maxRun + 1);
    const idx = (j, r) => j * (maxRun + 1) + r;
    const fw = new Float64Array((L + 1) * S), bw = new Float64Array((L + 1) * S);
    fw[idx(0, 0)] = 1;
    for (let i = 0; i < L; i++) {
      const base = i * S, nb = (i + 1) * S;
      for (let j = 0; j <= k; j++) for (let r = 0; r <= maxRun; r++) {
        const v = fw[base + idx(j, r)]; if (!v) continue;
        if (fixed[i] !== FIL) {
          if (r === 0) fw[nb + idx(j, 0)] += v * wE[i];
          else if (j < k && r === clue[j]) fw[nb + idx(j + 1, 0)] += v * wE[i];
        }
        if (fixed[i] !== EMP && j < k && r < clue[j]) fw[nb + idx(j, r + 1)] += v * wF[i];
      }
    }
    const lb = L * S;
    if (k === 0) bw[lb + idx(0, 0)] = 1;
    else { bw[lb + idx(k, 0)] = 1; bw[lb + idx(k - 1, clue[k - 1])] = 1; }
    for (let i = L - 1; i >= 0; i--) {
      const base = i * S, nb = (i + 1) * S;
      for (let j = 0; j <= k; j++) for (let r = 0; r <= maxRun; r++) {
        const v = bw[nb + idx(j, r)]; if (!v) continue;
        if (fixed[i] !== FIL && r === 0) { bw[base + idx(j, 0)] += v * wE[i]; if (j > 0) bw[base + idx(j - 1, clue[j - 1])] += v * wE[i]; }
        if (fixed[i] !== EMP && r > 0) bw[base + idx(j, r - 1)] += v * wF[i];
      }
    }
    for (let i = 0; i < L; i++) {
      const base = i * S, nb = (i + 1) * S;
      let wf = 0, we = 0;
      for (let j = 0; j <= k; j++) for (let r = 0; r <= maxRun; r++) {
        const v = fw[base + idx(j, r)]; if (!v) continue;
        if (fixed[i] !== FIL) {
          if (r === 0) we += v * wE[i] * bw[nb + idx(j, 0)];
          else if (j < k && r === clue[j]) we += v * wE[i] * bw[nb + idx(j + 1, 0)];
        }
        if (fixed[i] !== EMP && j < k && r < clue[j]) wf += v * wF[i] * bw[nb + idx(j, r + 1)];
      }
      wFill[i] = wf; wEmpty[i] = we;
    }
  }

  spMessages(rounds) {
    const { W, H, p } = this;
    const N = W * H;
    const etaRF = new Float64Array(N), etaRE = new Float64Array(N);
    const etaCF = new Float64Array(N), etaCE = new Float64Array(N);
    const nRF = new Float64Array(N), nRE = new Float64Array(N);
    const nCF = new Float64Array(N), nCE = new Float64Array(N);
    const wF = new Float64Array(70), wE = new Float64Array(70), fx = new Int8Array(70);
    const wFill = new Float64Array(70), wEmpty = new Float64Array(70);
    const g = this.g0;
    for (let round = 0; round < rounds; round++) {
      nRF.fill(0); nRE.fill(0); nCF.fill(0); nCE.fill(0);
      let maxChange = 0;
      for (let y = 0; y < H; y++) {
        if (this.work >= this.budget) return null;
        for (let x = 0; x < W; x++) { const c = y * W + x; fx[x] = g[c]; wF[x] = 1 - etaCE[c]; wE[x] = 1 - etaCF[c]; }
        this.work += 4 * this.dpCost(W, p.rows[y].length);
        this.spLineWeights(p.rows[y], wF.subarray(0, W), wE.subarray(0, W), fx.subarray(0, W), wFill, wEmpty);
        for (let x = 0; x < W; x++) { const c = y * W + x; const t = wFill[x] + wEmpty[x]; if (t > 0) { nRF[c] = wFill[x] / t; nRE[c] = wEmpty[x] / t; } }
      }
      for (let x = 0; x < W; x++) {
        if (this.work >= this.budget) return null;
        for (let y = 0; y < H; y++) { const c = y * W + x; fx[y] = g[c]; wF[y] = 1 - etaRE[c]; wE[y] = 1 - etaRF[c]; }
        this.work += 4 * this.dpCost(H, p.cols[x].length);
        this.spLineWeights(p.cols[x], wF.subarray(0, H), wE.subarray(0, H), fx.subarray(0, H), wFill, wEmpty);
        for (let y = 0; y < H; y++) { const c = y * W + x; const t = wFill[y] + wEmpty[y]; if (t > 0) { nCF[c] = wFill[y] / t; nCE[c] = wEmpty[y] / t; } }
      }
      for (let c = 0; c < N; c++) {
        maxChange = Math.max(maxChange, Math.abs(nRF[c] - etaRF[c]), Math.abs(nCF[c] - etaCF[c]));
        etaRF[c] += (nRF[c] - etaRF[c]) * 0.5; etaRE[c] += (nRE[c] - etaRE[c]) * 0.5;
        etaCF[c] += (nCF[c] - etaCF[c]) * 0.5; etaCE[c] += (nCE[c] - etaCE[c]) * 0.5;
      }
      if (maxChange < 1e-4) break;
    }
    const mr = new Float64Array(N), mc = new Float64Array(N), prior = new Float64Array(N);
    for (let c = 0; c < N; c++) {
      mr[c] = clamp(Math.log((etaRF[c] + 1e-6) / (etaRE[c] + 1e-6)), -8, 8);
      mc[c] = clamp(Math.log((etaCF[c] + 1e-6) / (etaCE[c] + 1e-6)), -8, 8);
    }
    return [mr, mc, prior];
  }

  deepSP(amount) {
    if (!this.bpOk) return null;
    this.budget = this.work + amount + 60000000;
    const msgs = this.spMessages(60);
    if (!msgs) return null;
    this.budget = this.work + amount;
    this.cache.clear();
    const params = { batchCap: 40, threshold: 4.5, noise: 0, rng: mulberry32(this.seed) };
    return this.searchBP(this.g0.slice(), new Set(), new Set(), msgs[0], msgs[1], msgs[2], 0, params);
  }

  deepVariant(amount, rounds, damping, pseed, amp) {
    if (!this.bpOk) return null;
    const mr = new Float64Array(this.W * this.H), mc = new Float64Array(this.W * this.H), prior = new Float64Array(this.W * this.H);
    this.budget = this.work + amount + 60000000;
    if (this.runBP(this.g0, mr, mc, rounds, damping, prior, 0) === 'contradiction') return null;
    this.budget = this.work + amount;
    if (amp > 0) {
      const rng = mulberry32(pseed);
      for (let c = 0; c < mr.length; c++) { mr[c] += (rng() - 0.5) * amp; mc[c] += (rng() - 0.5) * amp; }
    }
    // Cold cache: warm-cache discount charging shifts budget cutoffs inside the
    // search; cold-cache charging reproduces the standalone exploration.
    this.cache.clear();
    const params = { batchCap: 40, threshold: 4.5, noise: 0, rng: mulberry32(this.seed) };
    return this.searchBP(this.g0.slice(), new Set(), new Set(), mr, mc, prior, 0, params);
  }

  // Pass 2: extra attempts with a fresh budget (called only when pass 1 failed).
  // round > 0 varies seeds so repeated rounds explore differently (theory SAT stays incremental).
  solveMore(extraBudget, round = 0) {
    const rs = round * 7919;
    const totalBudget = this.work + extraBudget;
    // BP search again with plain parameters and a larger budget (pass 1 may have starved it).
    // Plain searchBP keeps identical parameters every round: a bigger budget then extends
    // the same deterministic search deeper instead of restarting a different one.
    const sbpShare = [0.50, 0.75, 0.85, 0.90][Math.min(round, 3)];
    this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * sbpShare));
    // Alternate the wide-batch parameter set on odd rounds: it cracks a different
    // subset of hard instances than the narrow-batch set.
    const params = round % 2 === 1
      ? { batchCap: 150, threshold: 5.5, noise: 0, rng: mulberry32(this.seed) }
      : { batchCap: 40, threshold: 4.5, noise: 0, rng: mulberry32(this.seed) };
    const rA = this.searchBP(this.g0.slice(), new Set(), new Set(), this.mr0, this.mc0, this.prior0, 0, params);
    if (rA) return rA;
    // BP decimation with reinforcement (cheap when it fails; different fixed points per seed).
    if (this.bpOk) {
      this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * 0.05));
      for (const [gamma, seedX, batch] of [[0.06, 0, 40], [0.1, 1234, 30], [0.05, 987, 25]]) {
        if (this.work >= this.budget) break;
        const rD = this.decimate(gamma, (seedX || round) ? (this.seed ^ seedX ^ rs) >>> 0 : 0, batch);
        if (rD) return rD;
      }
      for (const [seedX, minMsg] of [[0, 3], [2468, 2.2]]) {
        if (this.work >= this.budget) break;
        const rD = this.decimateAgree((seedX || round) ? (this.seed ^ seedX ^ rs) >>> 0 : 0, minMsg);
        if (rD) return rD;
      }
    }
    // DFS branching on BP-contested cells.
    if (this.bpOk) {
      this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * 0.10));
      this.nodes = 0;
      const nodeCap = Math.max(40, Math.floor(extraBudget * 0.10 / 2500000));
      const rF = this.dfsBP(this.g0.slice(), this.mr0, this.mc0, this.prior0, 0, nodeCap, mulberry32((this.seed ^ 0x51ab ^ rs) >>> 0));
      if (rF) return rF;
    }
    // Theory-CDCL SAT phase (incremental across calls; larger share in later rounds).
    const rS = this.satSolve(Math.floor(extraBudget * (round === 0 ? 0.20 : 0.35)));
    if (rS) return rS;
    // Exact finish from the best partial assignment found so far.
    if (this.best) {
      this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * 0.05));
      const r = this.exactFinish(this.best);
      if (r) return r;
    }
    // Local search restarts with new seeds.
    this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * 0.05));
    const rC = this.runLocalSearches(101 + rs, 40000);
    if (rC) return rC;
    // Gibbs annealing over line placements.
    if (this.bpOk) {
      this.budget = Math.min(totalBudget, this.work + Math.floor(extraBudget * 0.03));
      for (let a = 0; a < 3 && this.work < this.budget; a++) {
        const rngA = mulberry32((this.seed ^ Math.imul(a + 31 + rs, 2654435761)) >>> 0);
        const rAn = this.anneal(rngA, 90);
        if (rAn) return rAn;
      }
    }
    // BP search with smaller batches and perturbed selection (rest).
    this.budget = totalBudget;
    const params2 = { batchCap: 60, threshold: 5.0, noise: 1.0, rng: mulberry32((this.seed ^ 0x9e3779b9 ^ rs) >>> 0) };
    const rA2 = this.searchBP(this.g0.slice(), new Set(), new Set(), this.mr0, this.mc0, this.prior0, 0, params2);
    if (rA2) return rA2;
    return this.best ?? this.g0;
  }
}

// Fill unknowns by combined marginals (fallback completion; valid format always).
function fillFallback(puzzle, g) {
  const s = new Solver(puzzle, Infinity);
  const out = g.slice();
  for (let round = 0; round < 4; round++) {
    const st = s.propagate(out, null, null);
    if (st === 'solved' || st === 'contradiction') break;
    let any = false;
    for (let i = 0; i < out.length; i++) {
      if (out[i] !== UNK) continue;
      const y = (i / puzzle.W) | 0, x = i % puzzle.W;
      const rm = s.lineMarginal(out, 'r', y), cm = s.lineMarginal(out, 'c', x);
      let pf = 0.5;
      if (rm && cm) {
        const p1 = (rm.fillWays[x] + 1) / (rm.fillWays[x] + rm.emptyWays[x] + 2);
        const p2 = (cm.fillWays[y] + 1) / (cm.fillWays[y] + cm.emptyWays[y] + 2);
        pf = (p1 + p2) / 2;
      }
      out[i] = pf >= 0.5 ? FIL : EMP; any = true;
    }
    if (!any) break;
  }
  for (let i = 0; i < out.length; i++) if (out[i] === UNK) out[i] = EMP;
  return out;
}

function gridText(puzzle, g) {
  const rows = [];
  for (let y = 0; y < puzzle.H; y++) {
    let row = '';
    for (let x = 0; x < puzzle.W; x++) row += g[y * puzzle.W + x] === FIL ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// Budgets in DP work units (sum of L*(k+1) per DP). Two passes: pass 1 gives every puzzle a
// base budget; pass 2 redistributes the remaining total to unsolved puzzles by area.
const TOTAL_WORK = 1750000000;
function budgetFor(puzzle) {
  const area = puzzle.W * puzzle.H;
  if (area <= 700) return 10000000;
  if (area <= 1200) return 25000000;
  if (area <= 2600) return 60000000;
  return 160000000;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const order = [...puzzles].sort((a, b) => a.puzzle.W * a.puzzle.H - b.puzzle.W * b.puzzle.H);
const solvers = new Map();
const grids = new Map();
let totalUsed = 0;
for (const { id, puzzle } of order) {
  // Cap each pass-1 budget by a share of what remains, so four hard large puzzles
  // cannot consume the whole pool before the deep stage runs.
  const remaining = TOTAL_WORK - totalUsed;
  const budget = Math.min(budgetFor(puzzle), Math.max(20000000, Math.floor(remaining * 0.5)));
  const solver = new Solver(puzzle, budget);
  const g = solver.solve();
  solvers.set(id, solver);
  grids.set(id, g);
  totalUsed += solver.work;
}
// Write valid-format outputs as soon as pass 1 finishes, and refresh them after
// each stage, so a wall-clock kill can never leave an instance missing.
function writeAll() {
  for (const { id, puzzle } of puzzles) {
    const solver = solvers.get(id);
    let g = grids.get(id);
    if (!g) continue;
    if (!solver.verify(g)) g = fillFallback(puzzle, g);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, g));
  }
}
writeAll();
let unsolved = order.filter(({ id }) => !solvers.get(id).verify(grids.get(id)));
// Closest to solved first, so the pass-2 pool reaches the most finishable puzzles first.
unsolved.sort((a, b) => solvers.get(a.id).bestUnknown / (a.puzzle.W * a.puzzle.H) - solvers.get(b.id).bestUnknown / (b.puzzle.W * b.puzzle.H));
// Deep stage: one long plain searchBP attempt per unsolved puzzle (closest first),
// then a second pass with the wider-batch parameter set, which cracks a different
// subset of hard instances.
// Per-puzzle portfolio: method order follows the pass-1 phase signal (which
// parameter set got closer), so the method most likely to crack the instance
// runs first with a cap above its observed solving depth.
const pertFirst = [
  (solver, amount) => solver.deepVariant(amount, 14, 0.3, 11, 1.2),
  (solver, amount) => solver.deepVariant(amount, 80, 0.5, 0, 0),
  (solver, amount) => solver.deepSearchBP(amount, 150, 5.5),
  (solver, amount) => solver.deepSearchBP(amount, 40, 4.5),
  (solver, amount) => solver.deepVariant(amount, 20, 0.3, 22, 1.2),
  (solver, amount) => solver.deepVariant(amount, 10, 0.3, 22, 1.2),
];
const wideFirst = [
  (solver, amount) => solver.deepSearchBP(amount, 150, 5.5),
  (solver, amount) => solver.deepVariant(amount, 14, 0.3, 11, 1.2),
  (solver, amount) => solver.deepVariant(amount, 80, 0.5, 0, 0),
  (solver, amount) => solver.deepSearchBP(amount, 40, 4.5),
  (solver, amount) => solver.deepVariant(amount, 20, 0.3, 22, 1.2),
  (solver, amount) => solver.deepVariant(amount, 10, 0.3, 22, 1.2),
];
const bp80First = [
  (solver, amount) => solver.deepSP(amount),
  (solver, amount) => solver.deepVariant(amount, 80, 0.5, 0, 0),
  (solver, amount) => solver.deepVariant(amount, 14, 0.3, 11, 1.2),
  (solver, amount) => solver.deepSearchBP(amount, 150, 5.5),
  (solver, amount) => solver.deepSearchBP(amount, 40, 4.5),
  (solver, amount) => solver.deepVariant(amount, 20, 0.3, 22, 1.2),
  (solver, amount) => solver.deepVariant(amount, 10, 0.3, 22, 1.2),
];
const deepCapsPert = [450000000, 450000000, 700000000, 500000000, 450000000, 350000000];
const deepCapsWide = [700000000, 450000000, 450000000, 500000000, 450000000, 350000000];
const deepCapsBp80 = [500000000, 450000000, 450000000, 700000000, 500000000, 450000000, 350000000];
for (let ui = 0; ui < unsolved.length; ui++) {
  const { id } = unsolved[ui];
  const solver = solvers.get(id);
  if (solver.verify(grids.get(id))) continue;
  const poolLeft = TOTAL_WORK - totalUsed;
  if (poolLeft < 100000000) break;
  const remainingPuzzles = unsolved.length - ui;
  const puzzleCap = remainingPuzzles === 1 ? poolLeft : Math.floor(poolLeft * 0.62);
  const ratio = solver.bu150 !== undefined && solver.bu40 ? solver.bu150 / solver.bu40 : 1;
  const order = ratio < 0.3 ? wideFirst : ratio > 0.55 ? bp80First : pertFirst;
  const deepCaps = ratio < 0.3 ? deepCapsWide : ratio > 0.55 ? deepCapsBp80 : deepCapsPert;
  let spent = 0;
  for (let pi = 0; pi < order.length && spent < puzzleCap; pi++) {
    const amount = Math.min(deepCaps[pi], puzzleCap - spent);
    if (amount < 80000000) break;
    const before = solver.work;
    const g = order[pi](solver, amount);
    spent += solver.work - before;
    totalUsed += solver.work - before;
    if (g) { grids.set(id, g); break; }
  }
}
writeAll();
unsolved = unsolved.filter(({ id }) => !solvers.get(id).verify(grids.get(id)));
// Redistribute the remaining pool in rounds; work a solved puzzle did not use returns to the pool.
// Each round focuses 65% of the pool on one unsolved puzzle (rotating), so deep searches
// are not starved by splitting the pool evenly every round.
for (let round = 0; round < 4 && unsolved.length > 0 && totalUsed < TOTAL_WORK; round++) {
  const pool = TOTAL_WORK - totalUsed;
  // Reserve part of the pool for later rounds so focus can rotate.
  const spend = round < 3 ? Math.floor(pool * 0.55) : pool;
  const areaSum = unsolved.reduce((s, { puzzle }) => s + puzzle.W * puzzle.H, 0);
  const focusIdx = round % unsolved.length;
  const still = [];
  for (let ui = 0; ui < unsolved.length; ui++) {
    const { id, puzzle } = unsolved[ui];
    const solver = solvers.get(id);
    const share = unsolved.length === 1 ? 1 : ui === focusIdx ? 0.65 : 0.35 * (puzzle.W * puzzle.H) / Math.max(1, areaSum - unsolved[focusIdx].puzzle.W * unsolved[focusIdx].puzzle.H);
    const extra = Math.floor(spend * share);
    if (extra <= 0) { still.push({ id, puzzle }); continue; }
    const before = solver.work;
    const g = solver.solveMore(extra, round);
    grids.set(id, g);
    totalUsed += solver.work - before;
    if (!solver.verify(g)) still.push({ id, puzzle });
    if (totalUsed >= TOTAL_WORK) break;
  }
  unsolved = still;
  writeAll();
}
for (const { id, puzzle } of puzzles) {
  const solver = solvers.get(id);
  let g = grids.get(id);
  if (!solver.verify(g)) g = fillFallback(puzzle, g);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, g));
}
