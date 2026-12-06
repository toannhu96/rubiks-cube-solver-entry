// Two-phase Rubik's cube solver (own implementation) for rubiks-cube-solver-01.
// Phase 1 reduces a cube to the group G1 = <U, D, R2, L2, F2, B2>; phase 2 solves inside G1.
// A branch-and-bound search over both phases keeps the shortest solution found within a
// fixed node budget (deterministic: the budget counts nodes, never the clock).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const FACE = [];
for (let m = 0; m < 18; m++) FACE.push((m / 3) | 0);

// Facelet positions (Kociemba order) of each corner and edge cubie.
const CF = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11], [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EF = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25], [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// Quarter turns (clockwise) of U R F D L B as cubie permutations and orientation changes.
const BASE = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

type State = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

// Apply one cubie move to a state (positional composition).
function mul(s: State, m: State): State {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let t = 0; t < 8; t++) {
    const f = m.cp[t];
    cp[t] = s.cp[f];
    co[t] = (s.co[f] + m.co[t]) % 3;
  }
  for (let t = 0; t < 12; t++) {
    const f = m.ep[t];
    ep[t] = s.ep[f];
    eo[t] = (s.eo[f] + m.eo[t]) % 2;
  }
  return { cp, co, ep, eo };
}

// MV[m]: move m = face*3 + power (0 quarter, 1 half, 2 counter-quarter).
const MV: State[] = [];
for (let f = 0; f < 6; f++) {
  const id: State = {
    cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  const q = BASE[f] as State;
  const half = mul(mul(id, q), q);
  const ccw = mul(half, q);
  MV[3 * f] = mul(id, q);
  MV[3 * f + 1] = half;
  MV[3 * f + 2] = ccw;
}

const G1 = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U, D, R2, F2, L2, B2
const G1_INDEX = new Map(G1.map((m, k) => [m, k]));

// --- Coordinates -------------------------------------------------------------
function twistOf(s: State): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + s.co[i];
  return t;
}
function flipOf(s: State): number {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + s.eo[i];
  return f;
}
// Slice coordinate: which 4 of the 12 positions hold the UD-slice edges (8..11). Index 0 = positions 8..11.
const SLICE_IDX = new Int16Array(4096).fill(-1);
const SLICE_MASKS: number[] = [];
(function buildSlice() {
  const first = 0xf00;
  SLICE_MASKS.push(first);
  for (let mask = 0; mask < 4096; mask++) {
    if (mask !== first && popcount(mask) === 4) SLICE_MASKS.push(mask);
  }
  SLICE_MASKS.forEach((mask, i) => (SLICE_IDX[mask] = i));
})();
function popcount(x: number): number {
  let c = 0;
  while (x) {
    c += x & 1;
    x >>= 1;
  }
  return c;
}
function sliceOf(s: State): number {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (s.ep[i] >= 8) mask |= 1 << i;
  return SLICE_IDX[mask];
}
function stateFromTwist(t: number): State {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = t % 3;
    sum += co[i];
    t = Math.floor(t / 3);
  }
  co[7] = (3 - (sum % 3)) % 3;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co, ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0) };
}
function stateFromFlip(f: number): State {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = f % 2;
    sum += eo[i];
    f = Math.floor(f / 2);
  }
  eo[11] = sum % 2;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo };
}
function stateFromSlice(idx: number): State {
  const mask = SLICE_MASKS[idx];
  const ep = new Array(12);
  let a = 8, b = 0;
  for (let i = 0; i < 12; i++) ep[i] = mask & (1 << i) ? a++ : b++;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep, eo: new Array(12).fill(0) };
}

const TW_N = 2187, FL_N = 2048, SL_N = 495;
const twMove = new Uint16Array(TW_N * 18);
const flMove = new Uint16Array(FL_N * 18);
const slMove = new Uint16Array(SL_N * 18);
for (let t = 0; t < TW_N; t++) {
  const s = stateFromTwist(t);
  for (let m = 0; m < 18; m++) twMove[t * 18 + m] = twistOf(mul(s, MV[m]));
}
for (let f = 0; f < FL_N; f++) {
  const s = stateFromFlip(f);
  for (let m = 0; m < 18; m++) flMove[f * 18 + m] = flipOf(mul(s, MV[m]));
}
for (let k = 0; k < SL_N; k++) {
  const s = stateFromSlice(k);
  for (let m = 0; m < 18; m++) slMove[k * 18 + m] = sliceOf(mul(s, MV[m]));
}

// Permutation index (Lehmer code, mixed radix) for permutations of n elements.
function permIdx(p: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    idx = idx * (n - i) + c;
  }
  return idx;
}
function permFromIdx(idx: number, n: number): number[] {
  const c = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    c[i] = idx % (n - i);
    idx = Math.floor(idx / (n - i));
  }
  const left = Array.from({ length: n }, (_, i) => i);
  const p: number[] = [];
  for (let i = 0; i < n; i++) p.push(left.splice(c[i], 1)[0]);
  return p;
}

// Phase-2 move tables (G1 moves only): corner perm (40320), UD-edge perm (40320), UD-slice perm (24).
const N8 = 40320, N4 = 24;
const cpM2 = new Uint16Array(N8 * 10);
const epM2 = new Uint16Array(N8 * 10);
const spM2 = new Uint8Array(N4 * 10);
for (let k = 0; k < 10; k++) {
  const m = MV[G1[k]] as State;
  for (let t = 0; t < 8; t++) if (m.ep[t] > 7) throw new Error('G1 move leaves UD edges');
  for (let t = 8; t < 12; t++) if (m.ep[t] < 8) throw new Error('G1 move leaves slice');
}
for (let idx = 0; idx < N8; idx++) {
  const p = permFromIdx(idx, 8);
  for (let k = 0; k < 10; k++) {
    const m = MV[G1[k]] as State;
    const np = new Array(8), ne = new Array(8);
    for (let t = 0; t < 8; t++) {
      np[t] = p[m.cp[t]];
      ne[t] = p[m.ep[t]];
    }
    cpM2[idx * 10 + k] = permIdx(np, 8);
    epM2[idx * 10 + k] = permIdx(ne, 8);
  }
}
for (let idx = 0; idx < N4; idx++) {
  const p = permFromIdx(idx, 4);
  for (let k = 0; k < 10; k++) {
    const m = MV[G1[k]] as State;
    const ns = new Array(4);
    for (let t = 8; t < 12; t++) ns[t - 8] = p[m.ep[t] - 8];
    spM2[idx * 10 + k] = permIdx(ns, 4);
  }
}

// Pruning tables: exact move distances over the projected pair space, by BFS from the solved pair.
function bfsPrune(nA: number, nB: number, tA: Uint16Array, tB: Uint16Array | Uint8Array, K: number): Uint8Array {
  const N = nA * nB;
  const dist = new Uint8Array(N).fill(255);
  const q = new Int32Array(N);
  let head = 0, tail = 0;
  dist[0] = 0;
  q[tail++] = 0;
  while (head < tail) {
    const idx = q[head++];
    const a = Math.floor(idx / nB), b = idx - a * nB;
    const d = dist[idx] + 1;
    for (let k = 0; k < K; k++) {
      const ni = tA[a * K + k] * nB + tB[b * K + k];
      if (dist[ni] === 255) {
        dist[ni] = d;
        q[tail++] = ni;
      }
    }
  }
  return dist;
}

const ptTS = bfsPrune(TW_N, SL_N, twMove, slMove, 18);
const ptFS = bfsPrune(FL_N, SL_N, flMove, slMove, 18);
const pt2a = bfsPrune(N8, N4, cpM2, spM2, 10); // index cp*24 + sp
const pt2b = bfsPrune(N8, N4, epM2, spM2, 10); // index ep*24 + sp

// --- Search ------------------------------------------------------------------
let nodes = 0;
let nodeLimit = 0;
let aborted = false;

function dfs2(cpI: number, epI: number, spI: number, r: number, last: number, path: number[]): boolean {
  if (++nodes > nodeLimit) {
    aborted = true;
    return false;
  }
  if (r === 0) return cpI === 0 && epI === 0 && spI === 0;
  const h = Math.max(pt2a[cpI * 24 + spI], pt2b[epI * 24 + spI]);
  if (h > r) return false;
  for (let k = 0; k < 10; k++) {
    const m = G1[k];
    const f = FACE[m];
    if (f === last) continue;
    if (last >= 0 && f === (last + 3) % 6 && f < last) continue;
    path.push(m);
    if (dfs2(cpM2[cpI * 10 + k], epM2[epI * 10 + k], spM2[spI * 10 + k], r - 1, f, path)) return true;
    path.pop();
    if (aborted) return false;
  }
  return false;
}

function phase2(s: State, budget: number): number[] | null {
  const cpI = permIdx(s.cp, 8);
  const epI = permIdx(s.ep.slice(0, 8), 8);
  const spI = permIdx(s.ep.slice(8, 12).map((x) => x - 8), 4);
  const h = Math.max(pt2a[cpI * 24 + spI], pt2b[epI * 24 + spI]);
  for (let r = h; r <= budget; r++) {
    const path: number[] = [];
    if (dfs2(cpI, epI, spI, r, -1, path)) return path;
    if (aborted) return null;
  }
  return null;
}

// Shortest solution (half-turn count) found with at most maxLen moves within the node budget; null if none.
// Iterative deepening on the total length: the first length that yields a solution is the shortest one.
function solveCube(start: State, maxLen: number, limitNodes: number): number[] | null {
  nodes = 0;
  nodeLimit = limitNodes;
  aborted = false;
  const lower = Math.max(ptTS[twistOf(start) * SL_N + sliceOf(start)], ptFS[flipOf(start) * SL_N + sliceOf(start)]);
  void lower;
  for (let d1 = 0; d1 <= maxLen; d1++) {
    const found = searchBound(start, d1, maxLen);
    if (found) return found;
    if (aborted) return null;
  }
  return null;
}

function searchBound(start: State, d1max: number, maxLen: number): number[] | null {
  let limit = maxLen;
  let best: number[] | null = null;
  const path1: number[] = [];

  function dfs1(s: State, tw: number, fl: number, sl: number, d: number, last: number): void {
    if (++nodes > nodeLimit) {
      aborted = true;
      return;
    }
    const h1 = Math.max(ptTS[tw * SL_N + sl], ptFS[fl * SL_N + sl]);
    if (d + h1 > d1max || d + h1 > limit) return;
    if (tw === 0 && fl === 0 && sl === 0) {
      const p2 = phase2(s, limit - d);
      if (aborted) return;
      if (p2) {
        best = path1.concat(p2);
        limit = best.length - 1;
      }
    }
    if (d >= d1max) return;
    for (let m = 0; m < 18; m++) {
      const f = FACE[m];
      if (f === last) continue;
      if (last >= 0 && f === (last + 3) % 6 && f < last) continue;
      path1.push(m);
      dfs1(mul(s, MV[m]), twMove[tw * 18 + m], flMove[fl * 18 + m], slMove[sl * 18 + m], d + 1, f);
      path1.pop();
      if (aborted) return;
    }
  }

  dfs1(start, twistOf(start), flipOf(start), sliceOf(start), 0, -1);
  return best;
}

// --- Cube I/O ----------------------------------------------------------------
function parseCube(text: string): State | null {
  const s = text.trim();
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const name = s[CF[i][ori]] + s[CF[i][(ori + 1) % 3]] + s[CF[i][(ori + 2) % 3]];
    const j = CC.indexOf(name);
    if (j < 0) return null;
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let j = EC.indexOf(a + b), o = 0;
    if (j < 0) {
      j = EC.indexOf(b + a);
      o = 1;
    }
    if (j < 0) return null;
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function isSolved(s: State): boolean {
  return s.cp.every((v, i) => v === i) && s.co.every((v) => v === 0) && s.ep.every((v, i) => v === i) && s.eo.every((v) => v === 0);
}

function moveName(m: number): string {
  return FACES[FACE[m]] + ['', '2', "'"][m % 3];
}

const NODE_BUDGET = Number(process.env.RUBIKS_NODES ?? 2000000);
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const start = parseCube(readFileSync(join(I, id, 'cube.txt'), 'utf8'));
  if (start === null) throw new Error(`${id}/cube.txt names no cube`);
  let sol: number[] | null = null;
  for (const maxLen of [22, 26, 30]) {
    sol = solveCube(start, maxLen, NODE_BUDGET * (maxLen === 22 ? 1 : 4));
    if (sol) break;
  }
  if (sol === null) throw new Error(`${id}: no solution within budget`);
  let s = start;
  for (const m of sol) s = mul(s, MV[m]);
  if (!isSolved(s)) throw new Error(`${id}: internal check failed`);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol.map(moveName).join(' ') + '\n');
}
