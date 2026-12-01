//! A neuron as electrical cables: the cable equation on a branching tree, with Hodgkin-Huxley
//! sodium, potassium and leak channels in the membrane. Voltage is solved implicitly with the
//! Hines method (a tridiagonal solve on a tree), gates with exponential Euler, as NEURON and
//! Jaxley do.
//!
//! Units: um for geometry, ms, mV, uF/cm2, mS/cm2, ohm*cm, nA for injected current.

pub const SOMA: u8 = 0;
pub const DEND: u8 = 1;
pub const AXON: u8 = 2;

const E_NA: f64 = 50.0;
const E_K: f64 = -77.0;
const G_L: f64 = 0.3;
const CM: f64 = 1.0;
pub const V_REST: f64 = -65.0;

#[derive(Clone, Copy)]
struct Stim { node: usize, amp: f64, until: f64 }

pub struct Cell {
    pub n: usize,
    pub parent: Vec<i32>,
    pub pos: Vec<f32>,    // x, y, z per node
    pub radius: Vec<f32>,
    pub kind: Vec<u8>,
    area: Vec<f64>,       // cm2
    gax: Vec<f64>,        // mS, node to its parent
    seg_len: Vec<f64>,    // um, node to its parent
    seg_r: Vec<f64>,      // um, mean radius of that segment
    pub v: Vec<f64>,
    m: Vec<f64>, h: Vec<f64>, k: Vec<f64>,
    d: Vec<f64>, rhs: Vec<f64>,
    pub t: f64,
    pub dt: f64,
    pub ra: f64,
    pub gna: [f64; 3],    // by kind
    pub gk: [f64; 3],
    stims: Vec<Stim>,
    out: Vec<f32>,
}

/// Leak reversal that makes V_REST the resting potential for these channel densities.
fn e_leak(gna: f64, gk: f64) -> f64 {
    let [(am, bm), (ah, bh), (an, bn)] = rates(V_REST);
    let (m, h, n) = (am / (am + bm), ah / (ah + bh), an / (an + bn));
    let i = gna * m.powi(3) * h * (V_REST - E_NA) + gk * n.powi(4) * (V_REST - E_K);
    V_REST + i / G_L
}

fn rates(v: f64) -> [(f64, f64); 3] {
    let x = |a: f64, b: f64| if a.abs() < 1e-7 { b } else { a / (1.0 - (-a / b).exp()) };
    let am = 0.1 * x(v + 40.0, 10.0);
    let bm = 4.0 * (-(v + 65.0) / 18.0).exp();
    let ah = 0.07 * (-(v + 65.0) / 20.0).exp();
    let bh = 1.0 / (1.0 + (-(v + 35.0) / 10.0).exp());
    let an = 0.01 * x(v + 55.0, 10.0);
    let bn = 0.125 * (-(v + 65.0) / 80.0).exp();
    [(am, bm), (ah, bh), (an, bn)]
}

impl Cell {
    /// Build from nodes listed so that every parent comes before its children (root first, parent -1).
    pub fn new(parent: Vec<i32>, pos: Vec<f32>, radius: Vec<f32>, kind: Vec<u8>) -> Cell {
        let n = parent.len();
        let mut c = Cell {
            n, parent, pos, radius, kind,
            area: vec![0.0; n], gax: vec![0.0; n], seg_len: vec![0.0; n], seg_r: vec![0.0; n],
            v: vec![V_REST; n], m: vec![0.0; n], h: vec![0.0; n], k: vec![0.0; n],
            d: vec![0.0; n], rhs: vec![0.0; n],
            t: 0.0, dt: 0.025, ra: 100.0,
            gna: [120.0, 60.0, 120.0], gk: [36.0, 18.0, 36.0],
            stims: Vec::new(), out: vec![0.0; n],
        };
        c.geometry();
        c.reset();
        c
    }

    fn geometry(&mut self) {
        let um2 = 1e-8; // um2 -> cm2
        for i in 0..self.n {
            self.area[i] = if self.kind[i] == SOMA && self.parent[i] < 0 {
                4.0 * std::f64::consts::PI * (self.radius[i] as f64).powi(2) * um2
            } else { 0.0 };
        }
        for i in 0..self.n {
            let p = self.parent[i];
            if p < 0 { continue; }
            let p = p as usize;
            let (a, b) = (&self.pos[3 * i..3 * i + 3], &self.pos[3 * p..3 * p + 3]);
            let mut len = (((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) as f64).sqrt();
            // a segment leaving a spherical soma starts at its surface, not its centre
            if self.kind[p] == SOMA && self.parent[p] < 0 { len = (len - self.radius[p] as f64).max(1.0); }
            let len = len.max(0.5);
            let r = if self.kind[p] == SOMA { self.radius[i] as f64 } else { 0.5 * (self.radius[i] + self.radius[p]) as f64 };
            self.seg_len[i] = len;
            self.seg_r[i] = r;
            let lateral = 2.0 * std::f64::consts::PI * r * len * um2;
            self.area[i] += 0.5 * lateral;
            self.area[p] += 0.5 * lateral;
        }
        self.axial();
    }

    fn axial(&mut self) {
        for i in 0..self.n {
            if self.parent[i] < 0 { continue; }
            let (r, l) = (self.seg_r[i] * 1e-4, self.seg_len[i] * 1e-4); // cm
            self.gax[i] = std::f64::consts::PI * r * r / (self.ra * l) * 1e3; // S -> mS
        }
    }

    pub fn set_ra(&mut self, ra: f64) { self.ra = ra; self.axial(); }

    pub fn reset(&mut self) {
        let [(am, bm), (ah, bh), (an, bn)] = rates(V_REST);
        for i in 0..self.n {
            self.v[i] = V_REST;
            self.m[i] = am / (am + bm);
            self.h[i] = ah / (ah + bh);
            self.k[i] = an / (an + bn);
        }
        self.stims.clear();
        self.t = 0.0;
    }

    pub fn stimulate(&mut self, node: usize, amp_na: f64, dur_ms: f64) {
        if node < self.n { self.stims.push(Stim { node, amp: amp_na, until: self.t + dur_ms }); }
    }

    pub fn step(&mut self, count: u32) {
        let dt = self.dt;
        for _ in 0..count {
            // gates: exponential Euler at the present voltage
            for i in 0..self.n {
                let r = rates(self.v[i]);
                for (g, (a, b)) in [&mut self.m[i], &mut self.h[i], &mut self.k[i]].into_iter().zip(r) {
                    let tau = 1.0 / (a + b);
                    *g += (a * tau - *g) * (1.0 - (-dt / tau).exp());
                }
            }
            // voltage: backward Euler, membrane conductances frozen over the step
            let el = [0, 1, 2].map(|k| e_leak(self.gna[k], self.gk[k]));
            for i in 0..self.n {
                let kd = self.kind[i] as usize;
                let gna = self.gna[kd] * self.m[i].powi(3) * self.h[i];
                let gk = self.gk[kd] * self.k[i].powi(4);
                let a = self.area[i];
                let c = CM * a / dt;
                self.d[i] = c + (gna + gk + G_L) * a;
                self.rhs[i] = c * self.v[i] + (gna * E_NA + gk * E_K + G_L * el[kd]) * a;
            }
            for i in 0..self.n {
                let p = self.parent[i];
                if p >= 0 { self.d[i] += self.gax[i]; self.d[p as usize] += self.gax[i]; }
            }
            let t = self.t;
            self.stims.retain(|s| s.until > t);
            for s in &self.stims { self.rhs[s.node] += s.amp * 1e-3; } // nA -> uA
            // Hines: eliminate leaves towards the root, then substitute back out
            for i in (1..self.n).rev() {
                let p = self.parent[i];
                if p < 0 { continue; }
                let (p, g) = (p as usize, self.gax[i]);
                let f = g / self.d[i];
                self.d[p] -= f * g;
                self.rhs[p] += f * self.rhs[i];
            }
            for i in 0..self.n {
                let p = self.parent[i];
                self.v[i] = if p < 0 { self.rhs[i] / self.d[i] }
                    else { (self.rhs[i] + self.gax[i] * self.v[p as usize]) / self.d[i] };
            }
            self.t += dt;
        }
    }

    pub fn snapshot(&mut self) -> &[f32] {
        for (o, &v) in self.out.iter_mut().zip(&self.v) { *o = v as f32; }
        &self.out
    }
}

// ---- a made-up but plausible neuron -----------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 >> 11) as f64 / (1u64 << 53) as f64 }
    fn s(&mut self) -> f64 { 2.0 * self.f() - 1.0 }
}

struct Builder { parent: Vec<i32>, pos: Vec<f32>, radius: Vec<f32>, kind: Vec<u8>, rng: Rng }
impl Builder {
    fn add(&mut self, p: i32, x: [f64; 3], r: f64, k: u8) -> i32 {
        self.parent.push(p);
        self.pos.extend(x.iter().map(|&v| v as f32));
        self.radius.push(r as f32);
        self.kind.push(k);
        (self.parent.len() - 1) as i32
    }
    #[allow(clippy::too_many_arguments)]
    fn grow(&mut self, mut p: i32, mut x: [f64; 3], mut dir: [f64; 3], mut r: f64, mut len: f64, depth: u32, k: u8, wiggle: f64, branchy: f64) {
        let step = 8.0;
        while len > 0.0 {
            for c in 0..3 { dir[c] += wiggle * self.rng.s(); }
            let m = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
            for c in 0..3 { dir[c] /= m; x[c] += step * dir[c]; }
            r = (r * 0.99).max(0.3);
            p = self.add(p, x, r, k);
            len -= step;
            if depth < 6 && self.rng.f() < branchy {
                let mut d2 = dir;
                for c in 0..3 { d2[c] += 0.9 * self.rng.s(); }
                let l2 = len * (0.6 + 0.5 * self.rng.f());
                self.grow(p, x, d2, r * 0.8, l2, depth + 1, k, wiggle, branchy);
                for c in 0..3 { dir[c] -= 0.25 * (d2[c] - dir[c]); }
                r *= 0.85;
            }
        }
    }
}

/// A pyramidal-ish cell: a soma, a tufted apical dendrite, a skirt of basal dendrites and a long axon.
pub fn random_cell(seed: u64) -> Cell {
    let mut b = Builder { parent: vec![], pos: vec![], radius: vec![], kind: vec![], rng: Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1) };
    let soma = b.add(-1, [0.0; 3], 9.0, SOMA);
    let rs = 9.0;
    // apical dendrite: thick trunk heading up
    b.grow(soma, [0.0, rs, 0.0], [0.0, 1.0, 0.0], 2.2, 380.0, 1, DEND, 0.12, 0.08);
    // basal dendrites
    let nb = 5 + (b.rng.f() * 3.0) as usize;
    for i in 0..nb {
        let a = i as f64 / nb as f64 * std::f64::consts::TAU + 0.4 * b.rng.s();
        let dir = [a.cos(), -0.35 + 0.3 * b.rng.s(), a.sin()];
        let x = [rs * dir[0], rs * dir[1], rs * dir[2]];
        let len = 150.0 + 80.0 * b.rng.f();
        b.grow(soma, x, dir, 1.3, len, 2, DEND, 0.25, 0.10);
    }
    // axon: thin, long, heading down, few branches
    b.grow(soma, [0.0, -rs, 0.0], [0.0, -1.0, 0.0], 0.6, 700.0, 4, AXON, 0.08, 0.012);
    Cell::new(b.parent, b.pos, b.radius, b.kind)
}

/// Read an SWC morphology (id type x y z radius parent). Returns None if a parent comes after its child.
pub fn parse_swc(text: &str) -> Option<Cell> {
    let mut idx = std::collections::HashMap::new();
    let (mut parent, mut pos, mut radius, mut kind) = (vec![], vec![], vec![], vec![]);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') { continue; }
        let f: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if f.len() < 7 { continue; }
        let p = if f[6] < 0.0 { -1 } else { *idx.get(&(f[6] as i64))? };
        idx.insert(f[0] as i64, parent.len() as i32);
        parent.push(p);
        pos.extend([f[2] as f32, f[3] as f32, f[4] as f32]);
        radius.push((f[5] as f32).max(0.1));
        kind.push(match f[1] as i32 { 1 => SOMA, 2 => AXON, _ => DEND });
    }
    if parent.is_empty() { return None; }
    Some(Cell::new(parent, pos, radius, kind))
}

// ---- wasm exports -----------------------------------------------------------------------------

static mut CELL: Option<Cell> = None;
static mut BUF: Vec<u8> = Vec::new();

#[allow(static_mut_refs)]
fn cell() -> &'static mut Cell { unsafe { CELL.as_mut().unwrap() } }

#[no_mangle] pub extern "C" fn make_random(seed: u32) -> u32 { unsafe { CELL = Some(random_cell(seed as u64)); } cell().n as u32 }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn alloc(len: u32) -> *mut u8 { unsafe { BUF = vec![0; len as usize]; BUF.as_mut_ptr() } }
#[allow(static_mut_refs)]
#[no_mangle] pub extern "C" fn load_swc(len: u32) -> u32 {
    let text = unsafe { String::from_utf8_lossy(&BUF[..len as usize]).into_owned() };
    match parse_swc(&text) { Some(c) => { unsafe { CELL = Some(c); } cell().n as u32 } None => 0 }
}
#[no_mangle] pub extern "C" fn count() -> u32 { cell().n as u32 }
#[no_mangle] pub extern "C" fn positions() -> *const f32 { cell().pos.as_ptr() }
#[no_mangle] pub extern "C" fn radii() -> *const f32 { cell().radius.as_ptr() }
#[no_mangle] pub extern "C" fn parents() -> *const i32 { cell().parent.as_ptr() }
#[no_mangle] pub extern "C" fn kinds() -> *const u8 { cell().kind.as_ptr() }
#[no_mangle] pub extern "C" fn voltages() -> *const f32 { cell().snapshot().as_ptr() }
#[no_mangle] pub extern "C" fn time() -> f64 { cell().t }
#[no_mangle] pub extern "C" fn step(n: u32) { cell().step(n) }
#[no_mangle] pub extern "C" fn reset() { cell().reset() }
#[no_mangle] pub extern "C" fn stimulate(node: u32, amp: f64, dur: f64) { cell().stimulate(node as usize, amp, dur) }
#[no_mangle] pub extern "C" fn set_gna(kind: u32, g: f64) { let c = cell(); c.gna[kind as usize] = g; c.gk[kind as usize] = 0.3 * g; }
#[no_mangle] pub extern "C" fn set_ra(ra: f64) { cell().set_ra(ra) }

#[cfg(test)]
mod tests {
    use super::*;

    fn peak(c: &mut Cell, node: usize, ms: f64) -> (f64, f64) {
        let (mut vmax, mut tmax) = (f64::MIN, 0.0);
        let steps = (ms / c.dt) as u32;
        for _ in 0..steps { c.step(1); if c.v[node] > vmax { vmax = c.v[node]; tmax = c.t; } }
        (vmax, tmax)
    }

    #[test]
    fn rests_without_input() {
        let mut c = random_cell(1);
        c.step(4000);
        for &v in &c.v { assert!((v - V_REST).abs() < 1.0, "drifted to {v}"); }
    }

    #[test]
    fn hines_matches_dense_solve() {
        // a small branched tree; one implicit step must equal a dense Gaussian elimination
        let parent = vec![-1, 0, 1, 1, 0, 4];
        let pos: Vec<f32> = vec![0.,0.,0., 0.,20.,0., 0.,40.,0., 10.,35.,0., 0.,-20.,0., 0.,-40.,0.];
        let mut c = Cell::new(parent.clone(), pos, vec![5.0, 1.0, 0.8, 0.8, 0.5, 0.5], vec![SOMA, DEND, DEND, DEND, AXON, AXON]);
        c.stimulate(2, 1.0, 1.0);
        for (i, v) in c.v.iter_mut().enumerate() { *v = -65.0 + 7.0 * i as f64; }
        let v0 = c.v.clone();
        c.step(1);
        // rebuild the same linear system densely
        let n = 6; let dt = c.dt;
        let mut a = vec![vec![0.0; n]; n]; let mut b = vec![0.0; n];
        let mut cc = Cell::new(parent.clone(), c.pos.clone(), c.radius.clone(), c.kind.clone());
        cc.v = v0.clone();
        // advance gates exactly as step does
        for i in 0..n { let r = rates(cc.v[i]); for (g, (al, be)) in [&mut cc.m[i], &mut cc.h[i], &mut cc.k[i]].into_iter().zip(r) { let tau = 1.0 / (al + be); *g += (al * tau - *g) * (1.0 - (-dt / tau).exp()); } }
        for i in 0..n {
            let kd = cc.kind[i] as usize;
            let gna = cc.gna[kd] * cc.m[i].powi(3) * cc.h[i]; let gk = cc.gk[kd] * cc.k[i].powi(4);
            a[i][i] = CM * cc.area[i] / dt + (gna + gk + G_L) * cc.area[i];
            b[i] = CM * cc.area[i] / dt * v0[i] + (gna * E_NA + gk * E_K + G_L * e_leak(cc.gna[kd], cc.gk[kd])) * cc.area[i];
            if parent[i] >= 0 { let p = parent[i] as usize; let g = cc.gax[i]; a[i][i] += g; a[p][p] += g; a[i][p] -= g; a[p][i] -= g; }
        }
        b[2] += 1.0e-3;
        for col in 0..n { for row in col + 1..n { let f = a[row][col] / a[col][col]; for k in col..n { a[row][k] -= f * a[col][k]; } b[row] -= f * b[col]; } }
        let mut x = vec![0.0; n];
        for row in (0..n).rev() { let s: f64 = (row + 1..n).map(|k| a[row][k] * x[k]).sum(); x[row] = (b[row] - s) / a[row][row]; }
        for i in 0..n { assert!((x[i] - c.v[i]).abs() < 1e-9, "node {i}: {} vs {}", x[i], c.v[i]); }
    }

    #[test]
    fn soma_spike_runs_down_the_axon() {
        let mut c = random_cell(3);
        let tip = (0..c.n).rev().find(|&i| c.kind[i] == AXON).unwrap();
        c.stimulate(0, 3.0, 2.0);
        let mut c2 = random_cell(3);
        c2.stimulate(0, 3.0, 2.0);
        let (vs, ts) = peak(&mut c, 0, 15.0);
        let (va, ta) = peak(&mut c2, tip, 15.0);
        assert!(vs > 20.0, "no spike at soma: {vs}");
        assert!(va > 0.0, "spike did not reach the axon tip: {va}");
        assert!(ta > ts, "arrived before it left: {ts} {ta}");
    }

    #[test]
    fn passive_dendrite_attenuates() {
        let mut c = random_cell(5);
        c.gna = [0.0; 3]; c.gk = [0.0; 3];
        let tip = (0..c.n).find(|&i| c.kind[i] == DEND && (0..c.n).all(|j| c.parent[j] != i as i32)).unwrap();
        c.stimulate(tip, 0.05, 2.0);
        let mut c2 = random_cell(5); c2.gna = [0.0; 3]; c2.gk = [0.0; 3]; c2.stimulate(tip, 0.05, 2.0);
        let (vt, _) = peak(&mut c, tip, 5.0);
        let (vs, _) = peak(&mut c2, 0, 5.0);
        assert!(vt - V_REST > 5.0 * (vs - V_REST), "tip {vt} soma {vs}");
        assert!(vs > V_REST, "nothing reached the soma");
    }

    #[test]
    fn reads_swc() {
        let swc = "# test\n1 1 0 0 0 5 -1\n2 3 0 10 0 1 1\n3 3 0 20 0 1 2\n4 2 0 -10 0 0.5 1\n";
        let c = parse_swc(swc).unwrap();
        assert_eq!(c.n, 4);
        assert_eq!(c.parent, vec![-1, 0, 1, 0]);
        assert_eq!(c.kind, vec![SOMA, DEND, DEND, AXON]);
    }
}
