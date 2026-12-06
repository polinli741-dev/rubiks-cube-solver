// rubiks-cube-solver-01-run-20261206 — a self-written two-phase (Kociemba) solver.
//
// Design notes (all code here is original; the two-phase algorithm itself is
// Herbert Kociemba's published method):
//   * The cube model is built from first principles: every facelet gets a 3D
//     position and an outward normal on the net the task specifies (faces
//     U R F D L B, nine facelets each, Kociemba's order). A face turn is a
//     -90 degree rotation of one layer about that face's normal. Cubie move
//     tables are *derived* from those facelet permutations at startup, never
//     transcribed from any existing implementation.
//   * Coordinates are the standard two-phase ones: twist, flip and slice for
//     phase 1; corner permutation, UD-edge permutation and slice permutation
//     for phase 2. Move tables and BFS pruning tables are generated at
//     startup from the derived cubie moves.
//   * Search: phase 1 IDA* enumerates entries into the phase-2 subgroup;
//     phase 2 IDA* completes each one under a total-length cap. The solver
//     first finds any solution, then keeps re-searching with a tightened cap
//     while a fixed *node* budget lasts, and tries the cube under three
//     whole-cube orientations (the phase-1 subgroup singles out the UD axis,
//     so another axis often decomposes better).
//   * Determinism: the program never reads the clock or any other varying
//     source. Every search cut is a node counter, so two runs on the same
//     input explore exactly the same tree and write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

// ---------------------------------------------------------------------------
// Faces and moves. Face order: 0 U, 1 R, 2 F, 3 D, 4 L, 5 B.
// A move is face * 3 + power, power 0 = clockwise quarter, 1 = half,
// 2 = counter-clockwise quarter (half-turn metric: each counts one).
// ---------------------------------------------------------------------------
const FACE_LETTER = 'URFDLB';
const MOVE_NAME: string[] = [];
for (let f = 0; f < 6; f++)
  for (let p = 0; p < 3; p++)
    MOVE_NAME.push(FACE_LETTER[f] + (p === 1 ? '2' : p === 2 ? "'" : ''));

// ---------------------------------------------------------------------------
// Facelet geometry. Facelet index = face * 9 + row * 3 + col, the face seen
// from outside with U up for R, F, L, B; F at the bottom of U's picture and
// F at the top of D's picture (the net the task specifies).
// Each face is described by its outward normal, the direction its picture's
// rows run (row 0 -> row 2) and the direction its columns run (col 0 -> 2).
// ---------------------------------------------------------------------------
type V3 = [number, number, number];
const FACE_NORMAL: V3[] = [
  [0, 1, 0], // U
  [1, 0, 0], // R
  [0, 0, 1], // F
  [0, -1, 0], // D
  [-1, 0, 0], // L
  [0, 0, -1], // B
];
const FACE_ROWDOWN: V3[] = [
  [0, 0, 1], // U: rows run B -> F
  [0, -1, 0], // R: rows run U -> D
  [0, -1, 0], // F: rows run U -> D
  [0, 0, -1], // D: rows run F -> B
  [0, -1, 0], // L: rows run U -> D
  [0, -1, 0], // B: rows run U -> D
];
const FACE_COLRIGHT: V3[] = [
  [1, 0, 0], // U: cols run L -> R
  [0, 0, -1], // R: cols run F -> B
  [1, 0, 0], // F: cols run L -> R
  [1, 0, 0], // D: cols run L -> R
  [0, 0, 1], // L: cols run B -> F
  [-1, 0, 0], // B: cols run R -> L
];

const FACELET_POS: V3[] = new Array(54);
const FACELET_NORMAL: V3[] = new Array(54);
{
  for (let face = 0; face < 6; face++) {
    const n = FACE_NORMAL[face], rd = FACE_ROWDOWN[face], cd = FACE_COLRIGHT[face];
    for (let r = 0; r < 3; r++)
      for (let c = 0; c < 3; c++) {
        const i = face * 9 + r * 3 + c;
        FACELET_POS[i] = [
          n[0] + (r - 1) * rd[0] + (c - 1) * cd[0],
          n[1] + (r - 1) * rd[1] + (c - 1) * cd[1],
          n[2] + (r - 1) * rd[2] + (c - 1) * cd[2],
        ];
        FACELET_NORMAL[i] = n;
      }
  }
}
const FACELET_INDEX = new Map<string, number>();
for (let i = 0; i < 54; i++)
  FACELET_INDEX.set(FACELET_POS[i].join(',') + '|' + FACELET_NORMAL[i].join(','), i);

const cross = (a: V3, b: V3): V3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const dot = (a: V3, b: V3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// Rotate v by -90 degrees about unit axis a (Rodrigues, cos = 0, sin = -1):
// R(v) = a (a . v) - a x v.  A clockwise face turn, seen from outside the
// face, is exactly this rotation about the face's outward normal.
const rotMinus90 = (a: V3, v: V3): V3 => {
  const c = cross(a, v), d = dot(a, v);
  return [a[0] * d - c[0], a[1] * d - c[1], a[2] * d - c[2]];
};
// Rotate v by +90 degrees about unit axis a: R(v) = a (a . v) + a x v.
const rotPlus90 = (a: V3, v: V3): V3 => {
  const c = cross(a, v), d = dot(a, v);
  return [a[0] * d + c[0], a[1] * d + c[1], a[2] * d + c[2]];
};

// A permutation of the 54 facelets, in "destination" form:
// applying it to a facelet string s gives t with t[perm[i]] = s[i].
type Perm = Int8Array;
function faceletPermWhere(inLayer: (pos: V3) => boolean, rotate: (v: V3) => V3): Perm {
  const perm = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    if (!inLayer(FACELET_POS[i])) { perm[i] = i; continue; }
    const p = rotate(FACELET_POS[i]), n = rotate(FACELET_NORMAL[i]);
    const j = FACELET_INDEX.get(p.join(',') + '|' + n.join(','));
    if (j === undefined) throw new Error('facelet geometry is inconsistent');
    perm[i] = j;
  }
  return perm;
}
// The six clockwise quarter turns, derived from the geometry.
const FACE_TURN_PERM: Perm[] = FACE_NORMAL.map((n) =>
  faceletPermWhere((pos) => dot(pos, n) === 1, (v) => rotMinus90(n, v)));

function applyPermToString(perm: Perm, s: string): string {
  const t = new Array<string>(54);
  for (let i = 0; i < 54; i++) t[perm[i]] = s[i];
  return t.join('');
}

// ---------------------------------------------------------------------------
// Cubie model. Corners in Kociemba's order URF UFL ULB UBR DFR DLF DBL DRB,
// edges UR UF UL UB DR DF DL DB FR FL BL BR. A state says which cubie sits
// at each position (cp / ep) and how it is twisted (co / eo), orientation
// measured against the position's first-listed facelet, which is always a
// U/D facelet for corners and UD edges and an F/B facelet for slice edges.
// ---------------------------------------------------------------------------
const F = (face: number, n: number): number => face * 9 + n - 1;
const CORNER_FACELET: number[][] = [
  [F(0, 9), F(1, 1), F(2, 3)], [F(0, 7), F(2, 1), F(4, 3)],
  [F(0, 1), F(4, 1), F(5, 3)], [F(0, 3), F(5, 1), F(1, 3)],
  [F(3, 3), F(2, 9), F(1, 7)], [F(3, 1), F(4, 9), F(2, 7)],
  [F(3, 7), F(5, 9), F(4, 7)], [F(3, 9), F(1, 9), F(5, 7)],
];
const EDGE_FACELET: number[][] = [
  [F(0, 6), F(1, 2)], [F(0, 8), F(2, 2)], [F(0, 4), F(4, 2)], [F(0, 2), F(5, 2)],
  [F(3, 6), F(1, 8)], [F(3, 2), F(2, 8)], [F(3, 4), F(4, 8)], [F(3, 8), F(5, 8)],
  [F(2, 6), F(1, 4)], [F(2, 4), F(4, 6)], [F(5, 6), F(4, 4)], [F(5, 4), F(1, 6)],
];

interface Cubie {
  cp: Int8Array; co: Int8Array; ep: Int8Array; eo: Int8Array;
}
function identityCubie(): Cubie {
  return {
    cp: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Int8Array(8),
    ep: Int8Array.from([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Int8Array(12),
  };
}
// multiply(a, b) is the cube "a first, then b" in this representation:
// position i ends with the cubie that b brings to i, pulled through a.
function multiply(a: Cubie, b: Cubie, out: Cubie): void {
  for (let i = 0; i < 8; i++) {
    out.cp[i] = a.cp[b.cp[i]];
    out.co[i] = (a.co[b.cp[i]] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    out.ep[i] = a.ep[b.ep[i]];
    out.eo[i] = (a.eo[b.ep[i]] + b.eo[i]) & 1;
  }
}

// Read a cubie state off a labelled cube: labelAt[i] is the home facelet
// index of the sticker now at facelet i. Used to derive the move tables.
function cubieFromLabels(labelAt: Int8Array): Cubie {
  const owner = new Int8Array(54); // home facelet -> cubie id (corners 0..7, edges 8..19)
  const slot = new Int8Array(54); // home facelet -> its slot in its cubie's list
  CORNER_FACELET.forEach((list, c) => list.forEach((fl, s) => { owner[fl] = c; slot[fl] = s; }));
  EDGE_FACELET.forEach((list, e) => list.forEach((fl, s) => { owner[fl] = 8 + e; slot[fl] = s; }));
  const cube = identityCubie();
  for (let i = 0; i < 8; i++) {
    const list = CORNER_FACELET[i];
    cube.cp[i] = owner[labelAt[list[0]]];
    for (let j = 0; j < 3; j++)
      if (slot[labelAt[list[j]]] === 0) cube.co[i] = j;
  }
  for (let i = 0; i < 12; i++) {
    const list = EDGE_FACELET[i];
    cube.ep[i] = owner[labelAt[list[0]]] - 8;
    cube.eo[i] = slot[labelAt[list[0]]] === 0 ? 0 : 1;
  }
  return cube;
}

// The 18 moves as cubie states, derived from the facelet permutations.
const MOVE_CUBIE: Cubie[] = (() => {
  const moves: Cubie[] = [];
  const scratch = identityCubie();
  for (let face = 0; face < 6; face++) {
    const labels = new Int8Array(54);
    for (let i = 0; i < 54; i++) labels[FACE_TURN_PERM[face][i]] = i;
    const quarter = cubieFromLabels(labels);
    const half = identityCubie(); multiply(quarter, quarter, half);
    const threeQuarter = identityCubie(); multiply(half, quarter, threeQuarter);
    moves.push(quarter, half, threeQuarter);
  }
  void scratch;
  return moves;
})();

// Parse a facelet string (any whole-cube orientation of it) into a cubie
// state, reading colours relative to the centres the string itself carries.
export function fromFacelets(s: string): Cubie {
  if (s.length !== 54) throw new Error('facelet string must have 54 letters');
  const faceColor = new Array<string>(6);
  for (let f = 0; f < 6; f++) faceColor[f] = s[f * 9 + 4];
  const cornerSig: string[] = [], cornerPrimary: string[] = [];
  for (let c = 0; c < 8; c++) {
    const cols = CORNER_FACELET[c].map((fl) => faceColor[(fl / 9) | 0]);
    cornerSig.push(cols.slice().sort().join(''));
    cornerPrimary.push(cols[0]);
  }
  const edgeSig: string[] = [], edgePrimary: string[] = [];
  for (let e = 0; e < 12; e++) {
    const cols = EDGE_FACELET[e].map((fl) => faceColor[(fl / 9) | 0]);
    edgeSig.push(cols.slice().sort().join(''));
    edgePrimary.push(cols[0]);
  }
  const cube = identityCubie();
  for (let i = 0; i < 8; i++) {
    const sig = CORNER_FACELET[i].map((fl) => s[fl]).sort().join('');
    const c = cornerSig.indexOf(sig);
    if (c < 0) throw new Error('facelet string names no corner');
    cube.cp[i] = c;
    for (let j = 0; j < 3; j++)
      if (s[CORNER_FACELET[i][j]] === cornerPrimary[c]) cube.co[i] = j;
  }
  for (let i = 0; i < 12; i++) {
    const sig = EDGE_FACELET[i].map((fl) => s[fl]).sort().join('');
    const e = edgeSig.indexOf(sig);
    if (e < 0) throw new Error('facelet string names no edge');
    cube.ep[i] = e;
    cube.eo[i] = s[EDGE_FACELET[i][0]] === edgePrimary[e] ? 0 : 1;
  }
  return cube;
}

// Render a cubie state back to a facelet string (standard orientation).
export function toFacelets(cube: Cubie): string {
  const solved = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
  const out = new Array<string>(54).fill('');
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = solved[f * 9 + 4];
  for (let i = 0; i < 8; i++) {
    const c = cube.cp[i], o = cube.co[i];
    for (let k = 0; k < 3; k++)
      out[CORNER_FACELET[i][(k + o) % 3]] = solved[CORNER_FACELET[c][k]];
  }
  for (let i = 0; i < 12; i++) {
    const e = cube.ep[i], o = cube.eo[i];
    for (let k = 0; k < 2; k++)
      out[EDGE_FACELET[i][(k + o) % 2]] = solved[EDGE_FACELET[e][k]];
  }
  return out.join('');
}

// ---------------------------------------------------------------------------
// Coordinates. Twist: corner orientation in base 3 (first seven corners).
// Flip: edge orientation in base 2 (first eleven edges). Slice: which four
// of the twelve edge positions hold the slice edges (FR FL BL BR), ranked in
// colex order; the goal set {8, 9, 10, 11} has rank SLICE_GOAL.
// Phase 2: corner permutation and UD-edge permutation in factorial (Lehmer)
// code, slice permutation of the four slice edges inside the slice.
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push([]);
  for (let k = 0; k <= 12; k++)
    BINOM[n].push(k > n ? 0 : k === 0 || k === n ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
}

function getTwist(co: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
}
function setTwist(v: number, co: Int8Array): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = v % 3; sum += co[i]; v = (v / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
}
function getFlip(eo: Int8Array): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + eo[i];
  return v;
}
function setFlip(v: number, eo: Int8Array): void {
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (v >> (10 - i)) & 1; sum += eo[i]; }
  eo[11] = sum & 1;
}
function getSlice(ep: Int8Array): number {
  const p: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) p.push(i);
  return BINOM[p[3]][4] + BINOM[p[2]][3] + BINOM[p[1]][2] + BINOM[p[0]][1];
}
const SLICE_GOAL = BINOM[11][4] + BINOM[10][3] + BINOM[9][2] + BINOM[8][1]; // positions 8,9,10,11
function setSliceEp(rank: number, ep: Int8Array): void {
  const pos: number[] = [];
  let r = rank;
  let hi = 11;
  for (let k = 4; k >= 1; k--) {
    let p = hi;
    while (BINOM[p][k] > r) p--;
    pos.push(p);
    r -= BINOM[p][k];
    hi = p - 1;
  }
  pos.reverse();
  const isSlice = new Array<boolean>(12).fill(false);
  for (const p of pos) isSlice[p] = true;
  let nextSlice = 8, nextUD = 0;
  for (let i = 0; i < 12; i++) ep[i] = isSlice[i] ? nextSlice++ : nextUD++;
}
function getPerm8(a: ArrayLike<number>): number {
  let v = 0;
  for (let i = 0; i < 8; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 8; j++) if (a[j] < a[i]) cnt++;
    v += cnt * FACT[7 - i];
  }
  return v;
}
function setPerm8(v: number, out: Int8Array, offset: number): void {
  const avail = [0, 1, 2, 3, 4, 5, 6, 7];
  for (let i = 0; i < 8; i++) {
    const idx = (v / FACT[7 - i]) | 0;
    v -= idx * FACT[7 - i];
    out[offset + i] = avail.splice(idx, 1)[0];
  }
}
function getPerm4(a: ArrayLike<number>): number {
  let v = 0;
  for (let i = 0; i < 4; i++) {
    let cnt = 0;
    for (let j = i + 1; j < 4; j++) if (a[j] < a[i]) cnt++;
    v += cnt * FACT[3 - i];
  }
  return v;
}
function getSlicePerm(ep: Int8Array): number {
  return getPerm4([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]);
}
function getEdgeUD(ep: Int8Array): number {
  return getPerm8(ep.subarray(0, 8));
}

// ---------------------------------------------------------------------------
// Coordinate move tables, built by applying the derived cubie moves to a
// representative cube for each coordinate value.
// ---------------------------------------------------------------------------
function buildCoordTable(
  size: number,
  setRep: (v: number, cube: Cubie) => void,
  getCoord: (cube: Cubie) => number,
): Uint16Array {
  const table = new Uint16Array(size * 18);
  const rep = identityCubie();
  const out = identityCubie();
  for (let v = 0; v < size; v++) {
    const fresh = identityCubie();
    setRep(v, fresh);
    rep.cp.set(fresh.cp); rep.co.set(fresh.co); rep.ep.set(fresh.ep); rep.eo.set(fresh.eo);
    for (let m = 0; m < 18; m++) {
      multiply(rep, MOVE_CUBIE[m], out);
      table[v * 18 + m] = getCoord(out);
    }
  }
  return table;
}

const twistMove = buildCoordTable(2187,
  (v, c) => setTwist(v, c.co), (c) => getTwist(c.co));
const flipMove = buildCoordTable(2048,
  (v, c) => setFlip(v, c.eo), (c) => getFlip(c.eo));
const sliceMove = buildCoordTable(495,
  (v, c) => setSliceEp(v, c.ep), (c) => getSlice(c.ep));
const cornerMove = buildCoordTable(40320,
  (v, c) => setPerm8(v, c.cp, 0), (c) => getPerm8(c.cp));
const edgeUDMove = buildCoordTable(40320,
  (v, c) => setPerm8(v, c.ep, 0), (c) => getEdgeUD(c.ep));
const slicePermMove = buildCoordTable(24,
  (v, c) => {
    const avail = [0, 1, 2, 3];
    let x = v;
    for (let i = 0; i < 4; i++) {
      const idx = (x / FACT[3 - i]) | 0;
      x -= idx * FACT[3 - i];
      c.ep[8 + i] = 8 + avail.splice(idx, 1)[0];
    }
  },
  (c) => getSlicePerm(c.ep));

// ---------------------------------------------------------------------------
// Pruning tables: exact BFS distances in a projected coordinate pair, an
// admissible heuristic for the full space. Phase 1 pairs each orientation
// coordinate with slice position; phase 2 pairs each permutation coordinate
// with slice permutation, over phase-2 moves only.
// ---------------------------------------------------------------------------
const ALL_MOVES = Array.from({ length: 18 }, (_, i) => i);
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U,U2,U',D,D2,D',R2,L2,F2,B2
function buildPrune(
  sizeA: number, sizeB: number,
  tableA: Uint16Array, tableB: Uint16Array,
  moves: number[],
  rootB: number,
): Uint8Array {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  dist[rootB] = 0; // root pair (0, rootB): coordinate A already at its goal 0
  queue[tail++] = rootB;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = dist[cur] + 1;
    for (const m of moves) {
      const na = tableA[a * 18 + m], nb = tableB[b * 18 + m];
      const nIdx = na * sizeB + nb;
      if (dist[nIdx] === 255) { dist[nIdx] = d; queue[tail++] = nIdx; }
    }
  }
  return dist;
}
const pruneTwistSlice = buildPrune(2187, 495, twistMove, sliceMove, ALL_MOVES, SLICE_GOAL);
const pruneFlipSlice = buildPrune(2048, 495, flipMove, sliceMove, ALL_MOVES, SLICE_GOAL);
const pruneCornerSP = buildPrune(40320, 24, cornerMove, slicePermMove, PHASE2_MOVES, 0);
const pruneEdgeSP = buildPrune(40320, 24, edgeUDMove, slicePermMove, PHASE2_MOVES, 0);

// ---------------------------------------------------------------------------
// Search. A shared node budget object makes every cut deterministic.
// ---------------------------------------------------------------------------
interface Budget { nodes: number; limit: number; aborted: boolean }
const MAX_DEPTH = 28;

function opposite(face: number): number { return face < 3 ? face + 3 : face - 3; }
// Move-sequence pruning shared by both phases: never turn the same face
// twice running, and across opposite faces keep one canonical order
// (opposite faces commute, so no solution shape is lost).
function moveAllowed(face: number, prevFace: number): boolean {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  if (face === opposite(prevFace) && face < prevFace) return false;
  return true;
}

// Combine adjacent turns of one face (a phase boundary often creates
// them): powers add modulo four quarter turns, a full turn drops out.
// One stack pass also settles cascades created by a merge.
function mergeMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    const face = (m / 3) | 0, quarters = (m % 3) + 1;
    const top = out.length - 1;
    if (top >= 0 && ((out[top] / 3) | 0) === face) {
      const sum = ((out[top] % 3) + 1 + quarters) % 4;
      if (sum === 0) out.pop();
      else out[top] = face * 3 + (sum - 1);
    } else out.push(m);
  }
  return out;
}

class Solver {
  // Phase 1 stacks, per depth. The Cubie views are preallocated once so the
  // inner search allocates nothing.
  private p1twist = new Int32Array(MAX_DEPTH + 1);
  private p1flip = new Int32Array(MAX_DEPTH + 1);
  private p1slice = new Int32Array(MAX_DEPTH + 1);
  private p1path = new Int8Array(MAX_DEPTH + 1);
  private p1state: Cubie[] = [];
  // Phase 2 stacks, per depth.
  private p2corner = new Int32Array(MAX_DEPTH + 1);
  private p2edge = new Int32Array(MAX_DEPTH + 1);
  private p2sp = new Int32Array(MAX_DEPTH + 1);
  private p2path = new Int8Array(MAX_DEPTH + 1);

  private budget: Budget = { nodes: 0, limit: 0, aborted: false };
  private best: number[] | null = null;
  // Phase-2 failure cache: subgroup state -> largest completion depth
  // already proven impossible. Bounded; purely a speed device.
  private p2fail = new Map<number, number>();

  constructor() {
    const cp = new Int8Array((MAX_DEPTH + 1) * 8);
    const co = new Int8Array((MAX_DEPTH + 1) * 8);
    const ep = new Int8Array((MAX_DEPTH + 1) * 12);
    const eo = new Int8Array((MAX_DEPTH + 1) * 12);
    for (let d = 0; d <= MAX_DEPTH; d++)
      this.p1state.push({
        cp: cp.subarray(d * 8, d * 8 + 8), co: co.subarray(d * 8, d * 8 + 8),
        ep: ep.subarray(d * 12, d * 12 + 12), eo: eo.subarray(d * 12, d * 12 + 12),
      });
  }

  private phase2Heuristic(corner: number, edge: number, sp: number): number {
    const a = pruneCornerSP[corner * 24 + sp];
    const b = pruneEdgeSP[edge * 24 + sp];
    return a > b ? a : b;
  }

  // Depth-first phase 2: any completion of length <= maxDepth, or -1.
  // Returns the solution length found, with moves in p2path.
  private dfs2(depth: number, maxDepth: number): number {
    if (this.budget.aborted) return -1;
    const corner = this.p2corner[depth], edge = this.p2edge[depth], sp = this.p2sp[depth];
    if (corner === 0 && edge === 0 && sp === 0) return depth;
    if (depth === maxDepth) return -1;
    if (depth + this.phase2Heuristic(corner, edge, sp) > maxDepth) return -1;
    const prevFace = depth === 0 ? -1 : ((this.p2path[depth - 1] / 3) | 0);
    for (const m of PHASE2_MOVES) {
      const face = (m / 3) | 0;
      if (!moveAllowed(face, prevFace)) continue;
      if (++this.budget.nodes > this.budget.limit) { this.budget.aborted = true; return -1; }
      this.p2corner[depth + 1] = cornerMove[corner * 18 + m];
      this.p2edge[depth + 1] = edgeUDMove[edge * 18 + m];
      this.p2sp[depth + 1] = slicePermMove[sp * 18 + m];
      this.p2path[depth] = m;
      const r = this.dfs2(depth + 1, maxDepth);
      if (r >= 0) return r;
      if (this.budget.aborted) return -1;
    }
    return -1;
  }

  // Collect a phase-1 goal state reached by the current path: replay the
  // path to get its phase-2 coordinates and lower bound, and stash all of
  // it for the best-first completion pass.
  private replayScratch = identityCubie();
  private replayTmp = identityCubie();
  private goalPath = new Int8Array((1 << 16) * MAX_DEPTH); // flat move lists
  private goalCoord = new Int32Array(3 * (1 << 16)); // corner, edge, sp per state
  private goalLb = new Int16Array(1 << 16);
  private goalCount = 0;
  private collectGoal(d1: number): void {
    if (this.goalCount >= (1 << 16)) return;
    const st = this.replayScratch;
    const start = this.p1state[0];
    st.cp.set(start.cp); st.co.set(start.co); st.ep.set(start.ep); st.eo.set(start.eo);
    for (let i = 0; i < d1; i++) {
      multiply(st, MOVE_CUBIE[this.p1path[i]], this.replayTmp);
      st.cp.set(this.replayTmp.cp); st.co.set(this.replayTmp.co);
      st.ep.set(this.replayTmp.ep); st.eo.set(this.replayTmp.eo);
    }
    const corner0 = getPerm8(st.cp);
    const edge0 = getEdgeUD(st.ep);
    const sp0 = getSlicePerm(st.ep);
    const k = this.goalCount++;
    this.goalPath.set(this.p1path.subarray(0, d1), k * MAX_DEPTH);
    this.goalCoord[k * 3] = corner0;
    this.goalCoord[k * 3 + 1] = edge0;
    this.goalCoord[k * 3 + 2] = sp0;
    this.goalLb[k] = this.phase2Heuristic(corner0, edge0, sp0);
  }

  // Complete the k-th collected goal state if its lower bound fits the
  // current dynamic cap; on success record the improved best solution.
  private completeCollected(k: number, d1: number): void {
    const cap = (this.best === null ? 22 : this.best.length - 1) - d1;
    if (cap < 0 || this.goalLb[k] > cap) return;
    const corner0 = this.goalCoord[k * 3];
    const edge0 = this.goalCoord[k * 3 + 1];
    const sp0 = this.goalCoord[k * 3 + 2];
    const key = (corner0 * 40320 + edge0) * 24 + sp0;
    const failedAt = this.p2fail.get(key);
    if (failedAt !== undefined && cap <= failedAt) return;
    this.p2corner[0] = corner0;
    this.p2edge[0] = edge0;
    this.p2sp[0] = sp0;
    const len2 = this.dfs2(0, cap);
    if (len2 < 0) {
      if (!this.budget.aborted && this.p2fail.size < 4_000_000) {
        if (failedAt === undefined || cap > failedAt) this.p2fail.set(key, cap);
      }
      return;
    }
    const raw: number[] = [];
    for (let i = 0; i < d1; i++) raw.push(this.goalPath[k * MAX_DEPTH + i]);
    for (let i = 0; i < len2; i++) raw.push(this.p2path[i]);
    this.best = mergeMoves(raw);
  }

  // Enumerate every phase-1 prefix of length exactly d1 (pruning-bounded),
  // completing each one. Never stops early on success: later prefixes in
  // the same pass may complete shorter.
  private enum1(depth: number, d1: number): void {
    if (this.budget.aborted) return;
    if (depth === d1) {
      if (this.p1twist[depth] === 0 && this.p1flip[depth] === 0 &&
          this.p1slice[depth] === SLICE_GOAL) {
        this.collectGoal(d1);
      }
      return;
    }
    const prevFace = depth === 0 ? -1 : ((this.p1path[depth - 1] / 3) | 0);
    const tw = this.p1twist[depth], fl = this.p1flip[depth], sl = this.p1slice[depth];
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (!moveAllowed(face, prevFace)) continue;
      const ntw = twistMove[tw * 18 + m];
      const nfl = flipMove[fl * 18 + m];
      const nsl = sliceMove[sl * 18 + m];
      let h = pruneTwistSlice[ntw * 495 + nsl];
      const h2 = pruneFlipSlice[nfl * 495 + nsl];
      if (h2 > h) h = h2;
      if (depth + 1 + h > d1) continue;
      if (++this.budget.nodes > this.budget.limit) { this.budget.aborted = true; return; }
      this.p1twist[depth + 1] = ntw;
      this.p1flip[depth + 1] = nfl;
      this.p1slice[depth + 1] = nsl;
      this.p1path[depth] = m;
      this.enum1(depth + 1, d1);
      if (this.budget.aborted) return;
    }
  }

  private lowerBound(start: Cubie): number {
    const tw = getTwist(start.co), fl = getFlip(start.eo), sl = getSlice(start.ep);
    return Math.max(pruneTwistSlice[tw * 495 + sl], pruneFlipSlice[fl * 495 + sl]);
  }

  private isSolved(c: Cubie): boolean {
    for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
    return true;
  }

  // Solve one cube state within a node budget: enumerate phase-1 prefixes
  // by increasing length, completing each against a cap that tightens
  // whenever a shorter full solution is found.
  solve(start: Cubie, nodeLimit: number): number[] {
    if (this.isSolved(start)) return [];
    this.budget = { nodes: 0, limit: nodeLimit, aborted: false };
    this.best = null;
    this.p2fail.clear();
    const st0 = this.p1state[0];
    st0.cp.set(start.cp); st0.co.set(start.co);
    st0.ep.set(start.ep); st0.eo.set(start.eo);
    this.p1twist[0] = getTwist(start.co);
    this.p1flip[0] = getFlip(start.eo);
    this.p1slice[0] = getSlice(start.ep);
    const lb = this.lowerBound(start);
    for (let d1 = lb; d1 <= 14; d1++) {
      this.goalCount = 0;
      this.enum1(0, d1);
      if (this.budget.aborted) break;
      // Best-first: complete the collected goal states in order of their
      // phase-2 lower bound (ties by collection order — deterministic).
      const order = Array.from({ length: this.goalCount }, (_, i) => i);
      order.sort((a, b) => (this.goalLb[a] - this.goalLb[b]) || (a - b));
      for (const k of order) {
        this.completeCollected(k, d1);
        if (this.budget.aborted) break;
      }
      if (this.budget.aborted) break;
      if (this.best !== null && this.best.length <= 16) break;
    }
    return this.best ?? [];
  }
}

// ---------------------------------------------------------------------------
// Whole-cube orientations. Phase 1 singles out the UD axis, so the same
// cube decomposed about another axis often solves shorter. A rotation is
// another facelet permutation from the same geometry; a solution found in
// the rotated frame maps back face by face (the layer a rotated-frame move
// turns is the one whose centre the rotation carried there; proper
// rotations preserve turn direction and power).
// ---------------------------------------------------------------------------
interface Axis {
  perm: Perm | null; // null = identity
  faceBack: number[]; // rotated-frame face -> original face
}
function makeAxis(rotate: ((v: V3) => V3) | null): Axis {
  if (rotate === null) return { perm: null, faceBack: [0, 1, 2, 3, 4, 5] };
  const perm = faceletPermWhere(() => true, rotate);
  const faceBack = new Array<number>(6);
  for (let g = 0; g < 6; g++) {
    const f = (perm[g * 9 + 4] / 9) | 0;
    faceBack[f] = g;
  }
  return { perm, faceBack };
}
const AXES: Axis[] = [
  makeAxis(null),
  makeAxis((v) => rotPlus90([0, 0, 1], v)), // tumble about the F-B axis
  makeAxis((v) => rotPlus90([1, 0, 0], v)), // tumble about the R-L axis
];
// Per-axis node budgets, spent in order. An axis runs only while the best
// solution so far is still long enough to be worth improving: at 19 moves
// a cube already scores ~824 of 1000, and the remaining axes rarely pay
// for themselves. All budgets are node counts, never time, so the work —
// and hence the output — is identical on any machine.
const AXIS_BUDGET = [2_500_000, 2_000_000, 1_500_000];
const GOOD_ENOUGH = 19;
// If every axis somehow returns nothing (budget starvation on a very hard
// state), one deep single-axis run is the correctness safety net.
const FALLBACK_BUDGET = 12_000_000;

export function solveFacelets(facelets: string): number[] {
  const solver = new Solver();
  let best: number[] | null = null;
  for (let a = 0; a < AXES.length; a++) {
    if (best !== null && best.length <= GOOD_ENOUGH) break;
    const axis = AXES[a];
    const str = axis.perm === null ? facelets : applyPermToString(axis.perm, facelets);
    const state = fromFacelets(str);
    const sol = solver.solve(state, AXIS_BUDGET[a]);
    if (sol.length === 0 && !solverIsSolved(state)) continue;
    const mapped = axis.perm === null
      ? sol
      : sol.map((m) => axis.faceBack[(m / 3) | 0] * 3 + (m % 3));
    if (best === null || mapped.length < best.length) best = mapped;
  }
  if (best === null) {
    const state = fromFacelets(facelets);
    const sol = solver.solve(state, FALLBACK_BUDGET);
    if (sol.length > 0 || solverIsSolved(state)) best = sol;
  }
  return best ?? [];
}
function solverIsSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(inputDir).sort()) {
    let text = '\n';
    try {
      const facelets = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
      const moves = solveFacelets(facelets);
      text = moves.map((m) => MOVE_NAME[m]).join(' ') + '\n';
    } catch {
      text = '\n'; // an unreadable instance still gets a format-valid answer
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), text);
  }
}

const invokedDirectly =
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href;
if (invokedDirectly) main();
