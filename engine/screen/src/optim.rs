//! Ask-and-tell optimisers over the unit cube, as Robyn drives nevergrad:
//! `ng.p.Array(shape = (d,), lower = 0, upper = 1)`, several objectives
//! (NRMSE, DECOMP.RSSD and, with lift studies, MAPE.LIFT) and the reference
//! point `MultiobjectiveReference(1, ..., 1)` told before the search.
//!
//! * [`Algo::TwoPointsDe`] (Robyn's default) and [`Algo::De`] port
//!   nevergrad 1.0.12's `DifferentialEvolution` (`optimization/
//!   differentialevolution.py`) with its multi-objective adaptation: the
//!   "best" and the difference vectors are drawn from the Pareto front of
//!   everything told so far, and a child replaces its parent with
//!   probability equal to the weighted share of objectives it improves.
//! * [`Algo::CmaEs`] is CMA-ES as in Hansen (2016), "The CMA Evolution
//!   Strategy: A Tutorial" (arXiv:1604.00772), set up as nevergrad sets up
//!   pycma for a bounded array (start at the centre, `sigma0 = 0.3` in
//!   nevergrad's standardised units for d < 18, else 0.15, population
//!   `max(workers, 4 + floor(3 ln d))`), and scalarised as nevergrad does for
//!   single-objective optimisers: minus the hypervolume of the front with
//!   the new point (`optimization/multiobjective/core.py`). nevergrad wraps
//!   pycma, whose code was not ported. Robyn 3.12.1 with nevergrad 1.0.12
//!   cannot run CMA at all (it calls `set_objective_weights`, which only
//!   DE has), so this has no Robyn reference.
//! * [`Algo::RandomSearch`]: uniform draws, a baseline.
//!
//! Random numbers come from a seeded ChaCha8 stream, not numpy's Mersenne
//! Twister, so runs are reproducible but are not nevergrad's draws: the port
//! is checked statistically (`oracles/screen`), not draw for draw.
//!
//! nevergrad's standardised data for a bounded array is `(value - 0.5) * 6`
//! (sigma is a sixth of the range); setting data outside the bounds bounces
//! once off the border (`clip(2 clip(x) - x)`), and reading the value stores
//! the bounced point, so every population member lies in the cube.

use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// Which optimiser.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Algo {
    /// nevergrad `TwoPointsDE` (Robyn's default).
    #[default]
    TwoPointsDe,
    /// nevergrad `DE` (crossover rate 0.5, variable-wise).
    De,
    /// CMA-ES (Hansen's tutorial), hypervolume-scalarised.
    CmaEs,
    /// Uniform random search.
    RandomSearch,
}

/// One asked point.
#[derive(Clone, Debug)]
pub struct Asked {
    pub id: usize,
    /// Point in [0, 1]^d.
    pub value: Vec<f64>,
}

/// Ask-and-tell interface. `tell` takes every objective (lower is better).
pub trait Optimizer: Send {
    fn ask(&mut self, rng: &mut ChaCha8Rng) -> Asked;
    fn tell(&mut self, id: usize, losses: &[f64], rng: &mut ChaCha8Rng);
}

/// Build an optimiser for `dim` parameters, `workers` points per round and
/// `objectives` losses (with weights, nevergrad's `set_objective_weights`).
pub fn build(algo: Algo, dim: usize, workers: usize, weights: Vec<f64>) -> Box<dyn Optimizer> {
    match algo {
        Algo::TwoPointsDe => Box::new(De::new(dim, workers, weights, Crossover::TwoPoints)),
        Algo::De => Box::new(De::new(dim, workers, weights, Crossover::Rate(0.5))),
        Algo::CmaEs => Box::new(Cma::new(dim, workers, weights.len())),
        Algo::RandomSearch => Box::new(Random { dim, next: 0 }),
    }
}

const SIGMA: f64 = 1.0 / 6.0;

fn to_data(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| (x - 0.5) / SIGMA).collect()
}

/// nevergrad's "bouncing" bound on [0, 1].
fn bounce(x: f64) -> f64 {
    if (0.0..=1.0).contains(&x) {
        return x;
    }
    let c = x.clamp(0.0, 1.0);
    (2.0 * c - x).clamp(0.0, 1.0)
}

fn from_data(d: &[f64]) -> Vec<f64> {
    d.iter().map(|x| bounce(0.5 + x * SIGMA)).collect()
}

/// Indices of the non-dominated rows of `costs`, by nevergrad's filter
/// (`ParetoFront._filter_pareto_front`): walk the points in order, keeping
/// those strictly better than the current one in at least one objective.
/// Exact duplicates of a kept point are dropped.
pub fn nondominated(costs: &[Vec<f64>]) -> Vec<usize> {
    let mut eff: Vec<usize> = (0..costs.len()).collect();
    let mut next = 0usize;
    while next < eff.len() {
        let me = &costs[eff[next]];
        let keep: Vec<bool> = eff
            .iter()
            .enumerate()
            .map(|(k, &i)| k == next || costs[i].iter().zip(me).any(|(a, b)| a < b))
            .collect();
        let before = keep[..next].iter().filter(|&&b| b).count();
        eff = eff
            .into_iter()
            .zip(&keep)
            .filter_map(|(i, &k)| k.then_some(i))
            .collect();
        next = before + 1;
    }
    eff
}

// ---------------------------------------------------------------- random

struct Random {
    dim: usize,
    next: usize,
}

impl Optimizer for Random {
    fn ask(&mut self, rng: &mut ChaCha8Rng) -> Asked {
        let id = self.next;
        self.next += 1;
        Asked {
            id,
            value: (0..self.dim).map(|_| rng.random::<f64>()).collect(),
        }
    }
    fn tell(&mut self, _id: usize, _losses: &[f64], _rng: &mut ChaCha8Rng) {}
}

// ---------------------------------------------------------------- DE

#[derive(Clone, Copy, Debug)]
enum Crossover {
    TwoPoints,
    Rate(f64),
}

struct Cand {
    data: Vec<f64>,
    lineage: usize,
    losses: Option<Vec<f64>>,
}

/// nevergrad's `_DE` with `multiobjective_adaptation = True`.
struct De {
    dim: usize,
    llambda: usize,
    f1: f64,
    f2: f64,
    crossover: Crossover,
    weights: Vec<f64>,
    cands: Vec<Cand>,
    /// Population slots in insertion order: (lineage uid, current member).
    pop: Vec<(usize, usize)>,
    told: VecDeque<usize>,
    /// nevergrad's `OrderedSet` of asked lineages.
    asked: Vec<usize>,
    /// Every told candidate (the "pareto" list before filtering).
    pareto_raw: Vec<usize>,
    pareto: Vec<usize>,
    pareto_dirty: bool,
}

impl De {
    fn new(dim: usize, workers: usize, weights: Vec<f64>, crossover: Crossover) -> Self {
        De {
            dim,
            llambda: workers.max(30),
            f1: 0.8,
            f2: 0.8,
            crossover,
            weights,
            cands: Vec::new(),
            pop: Vec::new(),
            told: VecDeque::new(),
            asked: Vec::new(),
            pareto_raw: Vec::new(),
            pareto: Vec::new(),
            pareto_dirty: false,
        }
    }

    fn slot(&self, lineage: usize) -> Option<usize> {
        self.pop.iter().position(|&(l, _)| l == lineage)
    }

    fn pareto_front(&mut self) -> &[usize] {
        if self.pareto_dirty {
            let costs: Vec<Vec<f64>> = self
                .pareto_raw
                .iter()
                .map(|&i| self.cands[i].losses.clone().unwrap_or_default())
                .collect();
            let keep = nondominated(&costs);
            self.pareto_raw = keep.into_iter().map(|k| self.pareto_raw[k]).collect();
            self.pareto = self.pareto_raw.clone();
            self.pareto_dirty = false;
        }
        &self.pareto
    }

    fn uid_ask(&mut self) -> usize {
        let uid = if let Some(u) = self.told.pop_front() {
            u
        } else {
            self.asked[0]
        };
        if !self.asked.contains(&uid) {
            self.asked.push(uid);
        }
        uid
    }

    fn uid_tell(&mut self, uid: usize) {
        self.told.push_back(uid);
        if let Some(k) = self.asked.iter().position(|&u| u == uid) {
            self.asked.remove(k);
        }
    }

    fn cross(&self, donor: &mut [f64], individual: &[f64], rng: &mut ChaCha8Rng) {
        let dim = donor.len();
        match self.crossover {
            Crossover::TwoPoints if dim >= 4 => {
                // choice(dim + 1, size = 2, replace = False), sorted
                let a = rng.random_range(0..=dim);
                let mut b = rng.random_range(0..dim);
                if b >= a {
                    b += 1;
                }
                let mut bounds = [a.min(b), a.max(b)];
                if bounds[1] == dim && bounds[0] == 0 {
                    bounds[rng.random_range(0..2)] = rng.random_range(1..dim);
                }
                if rng.random::<bool>() {
                    donor[bounds[0]..bounds[1]].copy_from_slice(&individual[bounds[0]..bounds[1]]);
                } else {
                    donor[..bounds[0]].copy_from_slice(&individual[..bounds[0]]);
                    donor[bounds[1]..].copy_from_slice(&individual[bounds[1]..]);
                }
            }
            Crossover::TwoPoints => self.variablewise(donor, individual, 0.5, rng),
            Crossover::Rate(cr) => self.variablewise(donor, individual, cr, rng),
        }
    }

    fn variablewise(&self, donor: &mut [f64], individual: &[f64], cr: f64, rng: &mut ChaCha8Rng) {
        let r = rng.random_range(0..donor.len());
        for idx in 0..donor.len() {
            if idx != r && rng.random::<f64>() > cr {
                donor[idx] = individual[idx];
            }
        }
    }
}

impl Optimizer for De {
    fn ask(&mut self, rng: &mut ChaCha8Rng) -> Asked {
        let id = self.cands.len();
        if self.pop.len() < self.llambda {
            // Initialisation: the parametrisation's sample (uniform).
            let value: Vec<f64> = (0..self.dim).map(|_| rng.random::<f64>()).collect();
            self.cands.push(Cand {
                data: to_data(&value),
                lineage: id,
                losses: None,
            });
            self.pop.push((id, id));
            self.asked.push(id);
            return Asked { id, value };
        }
        let lineage = self.uid_ask();
        let slot = self.slot(lineage).expect("lineage in population");
        let parent = self.pop[slot].1;
        let data = self.cands[parent].data.clone();
        let n = self.pop.len();
        let mut a = self.pop[rng.random_range(0..n)].1;
        let mut b = self.pop[rng.random_range(0..n)].1;
        // Pessimistic best before any tell: the centre (nevergrad's initial
        // recommendation).
        let mut best: Option<usize> = None;
        let pareto = self.pareto_front().to_vec();
        if !pareto.is_empty() {
            best = Some(if pareto.contains(&parent) {
                parent
            } else {
                pareto[rng.random_range(0..pareto.len())]
            });
        }
        if pareto.len() > 2 {
            let i = rng.random_range(0..pareto.len());
            let mut j = rng.random_range(0..pareto.len() - 1);
            if j >= i {
                j += 1;
            }
            a = pareto[i];
            b = pareto[j];
        }
        let zero = vec![0.0; self.dim];
        let (da, db) = (&self.cands[a].data, &self.cands[b].data);
        let dbest = best.map(|k| &self.cands[k].data).unwrap_or(&zero);
        let mut donor: Vec<f64> = (0..self.dim)
            .map(|k| data[k] + self.f1 * (da[k] - db[k]) + self.f2 * (dbest[k] - data[k]))
            .collect();
        self.cross(&mut donor, &data, rng);
        let value = from_data(&donor);
        self.cands.push(Cand {
            data: to_data(&value),
            lineage,
            losses: None,
        });
        Asked { id, value }
    }

    fn tell(&mut self, id: usize, losses: &[f64], rng: &mut ChaCha8Rng) {
        self.cands[id].losses = Some(losses.to_vec());
        self.pareto_raw.push(id);
        self.pareto_dirty = true;
        let lineage = self.cands[id].lineage;
        let Some(slot) = self.slot(lineage) else {
            return;
        };
        self.uid_tell(lineage);
        let parent = self.pop[slot].1;
        let replace = match &self.cands[parent].losses {
            None => true,
            Some(pl) => {
                let wsum: f64 = self.weights.iter().sum();
                let better: f64 = losses
                    .iter()
                    .zip(pl)
                    .zip(&self.weights)
                    .map(|((c, p), w)| if c < p { *w } else { 0.0 })
                    .sum();
                better / wsum > rng.random::<f64>()
            }
        };
        if replace {
            self.pop[slot].1 = id;
        }
    }
}

// ---------------------------------------------------------------- hypervolume

/// Hypervolume dominated by `pts` (minimisation) below the reference `r`,
/// for 1 to 3 objectives. Points not strictly below `r` in every objective
/// add nothing.
pub fn hypervolume(pts: &[Vec<f64>], r: &[f64]) -> f64 {
    let inside: Vec<&Vec<f64>> = pts
        .iter()
        .filter(|p| p.iter().zip(r).all(|(a, b)| a < b))
        .collect();
    match r.len() {
        1 => inside.iter().map(|p| r[0] - p[0]).fold(0.0, f64::max),
        2 => hv2(inside.iter().map(|p| (p[0], p[1])).collect(), r[0], r[1]),
        3 => {
            let mut v: Vec<&Vec<f64>> = inside;
            v.sort_by(|a, b| a[2].total_cmp(&b[2]));
            let mut total = 0.0;
            for k in 0..v.len() {
                let top = if k + 1 < v.len() { v[k + 1][2] } else { r[2] };
                let h = top - v[k][2];
                if h > 0.0 {
                    let slice: Vec<(f64, f64)> = v[..=k].iter().map(|p| (p[0], p[1])).collect();
                    total += h * hv2(slice, r[0], r[1]);
                }
            }
            total
        }
        _ => f64::NAN,
    }
}

fn hv2(mut p: Vec<(f64, f64)>, r0: f64, r1: f64) -> f64 {
    p.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut area = 0.0;
    let mut ybest = r1;
    for (x, y) in p {
        if y < ybest {
            area += (r0 - x) * (ybest - y);
            ybest = y;
        }
    }
    area
}

/// nevergrad's `HypervolumePareto` with upper bounds and hypervolume on: the
/// scalar loss of a multi-objective point.
struct HvPareto {
    upper: Vec<f64>,
    best_volume: f64,
    front: Vec<Vec<f64>>,
}

impl HvPareto {
    fn add(&mut self, l: &[f64]) -> f64 {
        if l.iter()
            .zip(&self.upper)
            .any(|(a, b)| a - b > 0.0 || a.is_nan())
        {
            let excess: f64 = l
                .iter()
                .zip(&self.upper)
                .map(|(a, b)| {
                    if a.is_nan() {
                        f64::INFINITY
                    } else {
                        (a - b).max(0.0)
                    }
                })
                .sum();
            let loss = -excess;
            if loss > self.best_volume {
                self.best_volume = loss;
            }
            if self.best_volume < 0.0 {
                self.push(l);
            }
            return excess;
        }
        let mut with: Vec<Vec<f64>> = self.front.clone();
        with.push(l.to_vec());
        let new_volume = hypervolume(&with, &self.upper);
        if new_volume > self.best_volume {
            self.best_volume = new_volume;
            self.push(l);
            return -new_volume;
        }
        let mut dist = f64::INFINITY;
        for s in &self.front {
            if s.iter().zip(l).all(|(a, b)| a <= b) {
                let m = l
                    .iter()
                    .zip(s)
                    .map(|(a, b)| a - b)
                    .fold(f64::INFINITY, f64::min);
                dist = dist.min(m);
            }
        }
        -new_volume + dist
    }

    fn push(&mut self, l: &[f64]) {
        self.front.push(l.to_vec());
        let keep = nondominated(&self.front);
        self.front = keep.into_iter().map(|k| self.front[k].clone()).collect();
    }
}

// ---------------------------------------------------------------- CMA-ES

/// CMA-ES with (mu/mu_w, lambda) selection, Hansen (2016), Table 1 defaults.
struct Cma {
    dim: usize,
    lambda: usize,
    mu: usize,
    w: Vec<f64>,
    mueff: f64,
    cc: f64,
    cs: f64,
    c1: f64,
    cmu: f64,
    damps: f64,
    chi_n: f64,
    mean: Vec<f64>,
    sigma: f64,
    c: Vec<f64>,
    b: Vec<f64>,
    dvec: Vec<f64>,
    pc: Vec<f64>,
    ps: Vec<f64>,
    eigen_at: usize,
    evals: usize,
    queue: VecDeque<Vec<f64>>,
    asked: Vec<Vec<f64>>,
    told: Vec<(Vec<f64>, f64)>,
    hv: HvPareto,
}

impl Cma {
    fn new(dim: usize, workers: usize, objectives: usize) -> Self {
        let n = dim as f64;
        let lambda = workers.max(4 + (3.0 * n.ln()).floor() as usize);
        let mu = lambda / 2;
        let raw: Vec<f64> = (0..mu)
            .map(|i| ((lambda as f64 + 1.0) / 2.0).ln() - ((i + 1) as f64).ln())
            .collect();
        let s: f64 = raw.iter().sum();
        let w: Vec<f64> = raw.iter().map(|v| v / s).collect();
        let mueff = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
        let cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n);
        let cs = (mueff + 2.0) / (n + mueff + 5.0);
        let c1 = 2.0 / ((n + 1.3).powi(2) + mueff);
        let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0).powi(2) + mueff));
        let damps = 1.0 + 2.0 * (((mueff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
        let mut c = vec![0.0; dim * dim];
        let mut b = vec![0.0; dim * dim];
        for i in 0..dim {
            c[i * dim + i] = 1.0;
            b[i * dim + i] = 1.0;
        }
        Cma {
            dim,
            lambda,
            mu,
            w,
            mueff,
            cc,
            cs,
            c1,
            cmu,
            damps,
            chi_n,
            mean: vec![0.0; dim],
            sigma: if dim < 18 { 0.3 } else { 0.15 },
            c,
            b,
            dvec: vec![1.0; dim],
            pc: vec![0.0; dim],
            ps: vec![0.0; dim],
            eigen_at: 0,
            evals: 0,
            queue: VecDeque::new(),
            asked: Vec::new(),
            told: Vec::new(),
            hv: HvPareto {
                upper: vec![1.0; objectives],
                best_volume: f64::NEG_INFINITY,
                front: Vec::new(),
            },
        }
    }

    fn sample(&self, rng: &mut ChaCha8Rng) -> Vec<f64> {
        let d = self.dim;
        let z: Vec<f64> = (0..d)
            .map(|_| rng.sample::<f64, _>(StandardNormal))
            .collect();
        (0..d)
            .map(|i| {
                let bdz: f64 = (0..d)
                    .map(|k| self.b[i * d + k] * self.dvec[k] * z[k])
                    .sum();
                self.mean[i] + self.sigma * bdz
            })
            .collect()
    }

    fn update(&mut self, mut batch: Vec<(Vec<f64>, f64)>) {
        let d = self.dim;
        let n = d as f64;
        batch.sort_by(|a, b| a.1.total_cmp(&b.1));
        let old = self.mean.clone();
        for i in 0..d {
            self.mean[i] = (0..self.mu).map(|k| self.w[k] * batch[k].0[i]).sum();
        }
        self.evals += batch.len();
        let y: Vec<f64> = (0..d)
            .map(|i| (self.mean[i] - old[i]) / self.sigma)
            .collect();
        // C^{-1/2} y = B D^{-1} B' y
        let bt_y: Vec<f64> = (0..d)
            .map(|k| (0..d).map(|i| self.b[i * d + k] * y[i]).sum())
            .collect();
        let inv: Vec<f64> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|k| self.b[i * d + k] * bt_y[k] / self.dvec[k])
                    .sum()
            })
            .collect();
        let csn = (self.cs * (2.0 - self.cs) * self.mueff).sqrt();
        for (p, v) in self.ps.iter_mut().zip(&inv) {
            *p = (1.0 - self.cs) * *p + csn * v;
        }
        let ps_norm = self.ps.iter().map(|v| v * v).sum::<f64>().sqrt();
        let gens = (self.evals / self.lambda) as f64;
        let hsig = ps_norm / (1.0 - (1.0 - self.cs).powf(2.0 * gens)).sqrt() / self.chi_n
            < 1.4 + 2.0 / (n + 1.0);
        let ccn = (self.cc * (2.0 - self.cc) * self.mueff).sqrt();
        for (p, v) in self.pc.iter_mut().zip(&y) {
            *p = (1.0 - self.cc) * *p + if hsig { ccn * v } else { 0.0 };
        }
        let dh = if hsig { 0.0 } else { self.cc * (2.0 - self.cc) };
        for i in 0..d {
            for j in 0..=i {
                let rank_mu: f64 = (0..self.mu)
                    .map(|k| {
                        let yi = (batch[k].0[i] - old[i]) / self.sigma;
                        let yj = (batch[k].0[j] - old[j]) / self.sigma;
                        self.w[k] * yi * yj
                    })
                    .sum();
                let v = (1.0 - self.c1 - self.cmu) * self.c[i * d + j]
                    + self.c1 * (self.pc[i] * self.pc[j] + dh * self.c[i * d + j])
                    + self.cmu * rank_mu;
                self.c[i * d + j] = v;
                self.c[j * d + i] = v;
            }
        }
        self.sigma *= ((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)).exp();
        if self.evals - self.eigen_at
            > (self.lambda as f64 / (self.c1 + self.cmu) / n / 10.0) as usize
        {
            self.eigen_at = self.evals;
            let (vals, vecs) = jacobi_eigen(&self.c, d);
            self.b = vecs;
            self.dvec = vals.iter().map(|v| v.max(1e-300).sqrt()).collect();
        }
    }
}

impl Optimizer for Cma {
    fn ask(&mut self, rng: &mut ChaCha8Rng) -> Asked {
        if self.queue.is_empty() {
            for _ in 0..self.lambda {
                let s = self.sample(rng);
                self.queue.push_back(s);
            }
        }
        let x = self.queue.pop_front().expect("queued sample");
        let value = from_data(&x);
        let id = self.asked.len();
        // pycma is told the point as read back (bounced), like nevergrad.
        self.asked.push(to_data(&value));
        Asked { id, value }
    }

    fn tell(&mut self, id: usize, losses: &[f64], _rng: &mut ChaCha8Rng) {
        let loss = self.hv.add(losses);
        self.told.push((self.asked[id].clone(), loss));
        if self.told.len() >= self.lambda {
            let batch: Vec<(Vec<f64>, f64)> = self.told.drain(..self.lambda).collect();
            self.update(batch);
        }
    }
}

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations:
/// (eigenvalues, eigenvectors as columns, row-major).
fn jacobi_eigen(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m[i * n + j] * m[i * n + j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m[q * n + q] - m[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m[k * n + p];
                    let mkq = m[k * n + q];
                    m[k * n + p] = c * mkp - s * mkq;
                    m[k * n + q] = s * mkp + c * mkq;
                }
                for k in 0..n {
                    let mpk = m[p * n + k];
                    let mqk = m[q * n + k];
                    m[p * n + k] = c * mpk - s * mqk;
                    m[q * n + k] = s * mpk + c * mqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| m[i * n + i]).collect(), v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn nondominated_matches_nevergrad_filter() {
        let c = vec![
            vec![1.0, 5.0],
            vec![2.0, 2.0],
            vec![3.0, 3.0],
            vec![2.0, 2.0],
            vec![5.0, 1.0],
        ];
        // (3, 3) is dominated; the second (2, 2) is a duplicate.
        assert_eq!(nondominated(&c), vec![0, 1, 4]);
    }

    #[test]
    fn hypervolume_2d_and_3d() {
        let p = vec![vec![0.2, 0.6], vec![0.6, 0.2]];
        // union of [0.2,1]x[0.6,1] and [0.6,1]x[0.2,1]
        let hv = hypervolume(&p, &[1.0, 1.0]);
        assert!((hv - (0.8 * 0.4 + 0.4 * 0.8 - 0.4 * 0.4)).abs() < 1e-12);
        let q = vec![vec![0.5, 0.5, 0.5]];
        assert!((hypervolume(&q, &[1.0, 1.0, 1.0]) - 0.125).abs() < 1e-12);
        let q2 = vec![vec![0.5, 0.5, 0.5], vec![0.0, 0.0, 0.9]];
        assert!((hypervolume(&q2, &[1.0, 1.0, 1.0]) - (0.125 + 0.1 - 0.025)).abs() < 1e-12);
    }

    fn sphere(v: &[f64]) -> Vec<f64> {
        let a: f64 = v.iter().map(|x| (x - 0.3) * (x - 0.3)).sum();
        let b: f64 = v.iter().map(|x| (x - 0.7) * (x - 0.7)).sum();
        vec![a / v.len() as f64, b / v.len() as f64]
    }

    fn run(algo: Algo, seed: u64) -> f64 {
        let dim = 6;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut opt = build(algo, dim, 8, vec![1.0, 1.0]);
        let mut best = f64::INFINITY;
        for _ in 0..60 {
            let batch: Vec<Asked> = (0..8).map(|_| opt.ask(&mut rng)).collect();
            for a in &batch {
                let l = sphere(&a.value);
                best = best.min(l[0] + l[1]);
                opt.tell(a.id, &l, &mut rng);
            }
        }
        best
    }

    #[test]
    fn optimisers_beat_random_search() {
        // min of a + b is 2 * 0.04 = 0.08 at x = 0.5
        for algo in [Algo::TwoPointsDe, Algo::De, Algo::CmaEs] {
            let mine: f64 = (0..5).map(|s| run(algo, s)).sum::<f64>() / 5.0;
            let rs: f64 = (0..5).map(|s| run(Algo::RandomSearch, s)).sum::<f64>() / 5.0;
            assert!(mine < rs, "{algo:?}: {mine} vs random {rs}");
            assert!(mine < 0.09, "{algo:?}: {mine}");
        }
    }

    #[test]
    fn values_stay_in_the_cube_and_runs_repeat() {
        for algo in [Algo::TwoPointsDe, Algo::CmaEs] {
            let go = || {
                let mut rng = ChaCha8Rng::seed_from_u64(3);
                let mut opt = build(algo, 5, 4, vec![1.0, 1.0]);
                let mut out = Vec::new();
                for _ in 0..40 {
                    let a = opt.ask(&mut rng);
                    assert!(a.value.iter().all(|v| (0.0..=1.0).contains(v)));
                    let l = sphere(&a.value);
                    opt.tell(a.id, &l, &mut rng);
                    out.extend(a.value);
                }
                out
            };
            assert_eq!(go(), go());
        }
    }

    #[test]
    fn bounce_reflects_once() {
        assert_eq!(bounce(1.25), 0.75);
        assert_eq!(bounce(-0.25), 0.25);
        assert_eq!(bounce(3.0), 0.0);
        assert_eq!(bounce(0.4), 0.4);
    }
}
