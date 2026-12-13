//! The budget decision: one spend level per channel from a grid of
//! multipliers of its plan, to maximise expected profit (revenue minus spend)
//! with total spend at most a cap.
//!
//! Solved exactly over the grid by dynamic programming on spend, which is
//! cut into `units` equal steps of the cap. Each option is costed by its
//! change from the status quo's spend, rounded **up** to whole steps (a cut
//! saves a little less than it does, an increase costs a little more), and the
//! changes may add up to at most the cap's headroom over the status quo,
//! rounded down. So a plan the solver returns never spends over the cap
//! (beyond floating-point noise), and the status quo is always feasible when
//! it fits under the cap (its changes are exactly zero). The rounding only
//! ever rules out plans within a step per moved channel of the cap. Before
//! D624 options were rounded to the nearest step and the total given
//! `n_channels` steps of slack, so a plan could spend up to
//! `1.5 n_channels / units` over the cap (2-3% for 10-13 channels at 500
//! steps), which broke the exam's budget (1% tolerance). Ties go to the
//! option closest to the status quo, so a decision only changes when
//! something is gained.

use crate::error::{Result, VoiError};

#[derive(Clone, Debug)]
pub struct Problem {
    pub n_channels: usize,
    pub n_levels: usize,
    /// `[j][k]` spend of channel `j` at level `k` over the decision horizon.
    pub cost: Vec<f64>,
    /// `[j][k]` whether the level is allowed (bounds, fixed channels).
    pub allowed: Vec<bool>,
    /// `[j]` the status quo level, used to break ties.
    pub status_quo: Vec<usize>,
    pub cap: f64,
    pub units: usize,
    /// `[j][k]` the option's change in spend from the status quo, in steps of
    /// the cap rounded up, shifted so the channel's least option is zero.
    cost_units: Vec<usize>,
    /// The most the shifted steps may add up to (the cap's headroom over the
    /// status quo, rounded down, plus every channel's shift).
    capacity: usize,
    /// Today's plan in shifted steps: ties go to the end state nearest it.
    sq_units: usize,
}

impl Problem {
    pub fn new(
        n_channels: usize,
        n_levels: usize,
        cost: Vec<f64>,
        allowed: Vec<bool>,
        status_quo: Vec<usize>,
        cap: f64,
        units: usize,
    ) -> Result<Self> {
        let mk = n_channels * n_levels;
        if n_channels == 0 || n_levels == 0 {
            return Err(VoiError::Shape("no channels or levels".into()));
        }
        if cost.len() != mk || allowed.len() != mk || status_quo.len() != n_channels {
            return Err(VoiError::Shape(
                "cost and allowed need channels x levels values, status_quo one per channel".into(),
            ));
        }
        if cost.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(VoiError::Invalid(
                "costs must be finite and non-negative".into(),
            ));
        }
        if !(cap.is_finite() && cap > 0.0) || units == 0 {
            return Err(VoiError::Invalid(
                "the cap and units must be positive".into(),
            ));
        }
        for j in 0..n_channels {
            let k = status_quo[j];
            if k >= n_levels {
                return Err(VoiError::Invalid(format!("channel {j}: no level {k}")));
            }
            if !(0..n_levels).any(|k| allowed[j * n_levels + k]) {
                return Err(VoiError::Invalid(format!(
                    "channel {j} has no allowed level"
                )));
            }
        }
        let step = cap / units as f64;
        // steps of a change in spend, rounded up (a sliver of float noise aside)
        let up = |x: f64| (x / step - 1e-9).ceil() as i64;
        let sq_spend: f64 = (0..n_channels)
            .map(|j| cost[j * n_levels + status_quo[j]])
            .sum();
        let mut delta = vec![0i64; mk];
        let mut shift_total: i64 = 0;
        for j in 0..n_channels {
            let c0 = cost[j * n_levels + status_quo[j]];
            for k in 0..n_levels {
                delta[j * n_levels + k] = up(cost[j * n_levels + k] - c0);
            }
            let least = (0..n_levels)
                .filter(|&k| allowed[j * n_levels + k])
                .map(|k| delta[j * n_levels + k])
                .min()
                .unwrap_or(0);
            for k in 0..n_levels {
                delta[j * n_levels + k] -= least;
            }
            shift_total -= least;
        }
        // the headroom, rounded down (float noise of a cap equal to the status
        // quo's spend rounds to zero, not to minus one step)
        let headroom = ((cap - sq_spend) / step + 1e-9).floor() as i64;
        let mut capacity = headroom + shift_total;
        let mut allowed_now = allowed.clone();
        if capacity < 0 {
            // the rounding can refuse a cap the cheapest plan truly fits (cuts
            // rounded up, headroom down): then that plan, exactly, is the answer
            let cheapest: Vec<usize> = (0..n_channels)
                .map(|j| {
                    (0..n_levels)
                        .filter(|&k| allowed[j * n_levels + k])
                        .min_by(|&a, &b| cost[j * n_levels + a].total_cmp(&cost[j * n_levels + b]))
                        .unwrap_or(0)
                })
                .collect();
            let least: f64 = (0..n_channels)
                .map(|j| cost[j * n_levels + cheapest[j]])
                .sum();
            if least > cap * (1.0 + 1e-9) {
                return Err(VoiError::Invalid(format!(
                    "the cap ({cap:.0}) is below the least the allowed levels can spend \
                     ({least:.0})"
                )));
            }
            for j in 0..n_channels {
                for k in 0..n_levels {
                    allowed_now[j * n_levels + k] = k == cheapest[j];
                }
                delta[j * n_levels + cheapest[j]] = 0;
            }
            capacity = 0;
        }
        let cost_units: Vec<usize> = delta
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                if allowed_now[i] {
                    d as usize
                } else {
                    usize::MAX
                }
            })
            .collect();
        // today's plan in shifted steps (defined whether or not it is allowed): the
        // tie-break's target
        let sq_units = (shift_total.max(0) as usize).min(capacity as usize);
        Ok(Self {
            n_channels,
            n_levels,
            cost,
            allowed: allowed_now,
            status_quo,
            cap,
            units,
            cost_units,
            capacity: capacity as usize,
            sq_units,
        })
    }

    pub fn spend(&self, choice: &[usize]) -> f64 {
        choice
            .iter()
            .enumerate()
            .map(|(j, &k)| self.cost[j * self.n_levels + k])
            .sum()
    }

    /// Profit of `choice` given expected revenue `value[j][k]`.
    pub fn profit(&self, value: &[f64], choice: &[usize]) -> f64 {
        choice
            .iter()
            .enumerate()
            .map(|(j, &k)| value[j * self.n_levels + k] - self.cost[j * self.n_levels + k])
            .sum()
    }

    /// The best allowed choice for expected revenue `value[j][k]`.
    pub fn optimise(&self, value: &[f64]) -> Vec<usize> {
        let (m, kn) = (self.n_channels, self.n_levels);
        let cap_u = self.capacity;
        let neg = f64::NEG_INFINITY;
        // best[u]: best profit of the channels so far using exactly u steps
        // and dist[u]: the cumulative distance from the status quo (in levels) of
        // that best path, the secondary objective: among equal profits, the plan
        // that moves least
        let mut best = vec![neg; cap_u + 1];
        best[0] = 0.0;
        let mut dist = vec![0usize; cap_u + 1];
        let mut pick = vec![usize::MAX; m * (cap_u + 1)];
        let mut next = vec![neg; cap_u + 1];
        let mut next_dist = vec![0usize; cap_u + 1];
        for j in 0..m {
            next.iter_mut().for_each(|v| *v = neg);
            let sq = self.status_quo[j];
            for u in 0..=cap_u {
                let bu = best[u];
                if bu == neg {
                    continue;
                }
                for k in (0..kn).filter(|&k| self.allowed[j * kn + k]) {
                    let cu = self.cost_units[j * kn + k];
                    if cu > cap_u - u {
                        continue;
                    }
                    let v = u + cu;
                    let p = bu + value[j * kn + k] - self.cost[j * kn + k];
                    let d = dist[u] + (k as i64 - sq as i64).unsigned_abs() as usize;
                    let cur = next[v];
                    if better(p, d, cur, next_dist[v]) {
                        next[v] = p;
                        next_dist[v] = d;
                        pick[j * (cap_u + 1) + v] = k * (cap_u + 1) + u;
                    }
                }
            }
            std::mem::swap(&mut best, &mut next);
            std::mem::swap(&mut dist, &mut next_dist);
        }
        // the best end state; ties to the status quo's spend
        let sq_u = self.sq_units;
        let mut end = usize::MAX;
        let (mut top, mut top_d) = (neg, 0usize);
        let mut order: Vec<usize> = (0..=cap_u).collect();
        order.sort_by_key(|&u| (u as i64 - sq_u as i64).unsigned_abs());
        for u in order {
            if best[u] == neg {
                continue;
            }
            if better(best[u], dist[u], top, top_d) {
                top = best[u];
                top_d = dist[u];
                end = u;
            }
        }
        let mut choice = vec![0; m];
        let mut u = end;
        for j in (0..m).rev() {
            let code = pick[j * (cap_u + 1) + u];
            let (k, prev) = (code / (cap_u + 1), code % (cap_u + 1));
            choice[j] = k;
            u = prev;
        }
        choice
    }
}

/// Profit `p` with distance `d` beats `cur` with `cur_d`: strictly more profit (beyond
/// rounding), or the same profit and strictly less distance from the status quo.
fn better(p: f64, d: usize, cur: f64, cur_d: usize) -> bool {
    if cur == f64::NEG_INFINITY {
        return true;
    }
    let tol = 1e-12 * (1.0 + p.abs().max(cur.abs()));
    p > cur + tol || (p >= cur - tol && d < cur_d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(p: &Problem, value: &[f64]) -> f64 {
        let (m, kn) = (p.n_channels, p.n_levels);
        let mut best = f64::NEG_INFINITY;
        let total = kn.pow(m as u32);
        for code in 0..total {
            let mut c = code;
            let mut choice = vec![0; m];
            for slot in choice.iter_mut() {
                *slot = c % kn;
                c /= kn;
            }
            if choice
                .iter()
                .enumerate()
                .any(|(j, &k)| !p.allowed[j * kn + k])
            {
                continue;
            }
            let units: usize = choice
                .iter()
                .enumerate()
                .map(|(j, &k)| p.cost_units[j * kn + k])
                .sum();
            if units > p.capacity {
                continue;
            }
            best = best.max(p.profit(value, &choice));
        }
        best
    }

    #[test]
    fn dynamic_programme_matches_brute_force() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mults = [0.0, 0.5, 1.0, 1.5, 2.0];
        for _ in 0..50 {
            let m = 3;
            let base: Vec<f64> = (0..m).map(|_| 10.0 + 90.0 * rnd()).collect();
            let cost: Vec<f64> = base
                .iter()
                .flat_map(|b| mults.iter().map(move |x| b * x))
                .collect();
            // concave-ish revenue with random scale
            let value: Vec<f64> = base
                .iter()
                .flat_map(|b| {
                    let r = 0.5 + 2.0 * rnd();
                    mults
                        .iter()
                        .map(move |x| r * b * (1.0 - (-x).exp()) * 1.6)
                        .collect::<Vec<_>>()
                })
                .collect();
            let cap: f64 = base.iter().sum::<f64>() * (0.6 + 0.8 * rnd());
            let p = Problem::new(m, 5, cost, vec![true; m * 5], vec![2; m], cap, 400).unwrap();
            let d = p.optimise(&value);
            let got = p.profit(&value, &d);
            assert!((got - brute(&p, &value)).abs() < 1e-9, "{got} vs brute");
        }
    }

    #[test]
    fn status_quo_is_feasible_at_todays_cap_and_kept_on_ties() {
        let base = [100.0, 50.0];
        let mults = [0.0, 1.0, 2.0];
        let cost: Vec<f64> = base
            .iter()
            .flat_map(|b| mults.iter().map(move |x| b * x))
            .collect();
        // revenue equals spend everywhere: every choice has profit zero
        let value = cost.clone();
        let p = Problem::new(2, 3, cost, vec![true; 6], vec![1, 1], 150.0, 1000).unwrap();
        assert_eq!(p.optimise(&value), vec![1, 1]);
    }

    #[test]
    fn fixed_channels_stay() {
        let cost = vec![0.0, 10.0, 20.0, 0.0, 10.0, 20.0];
        let value = vec![0.0, 30.0, 60.0, 0.0, 1.0, 2.0];
        let allowed = vec![true, true, true, false, true, false];
        let p = Problem::new(2, 3, cost, allowed, vec![1, 1], 40.0, 100).unwrap();
        // channel 0 doubles, channel 1 is fixed at its plan
        assert_eq!(p.optimise(&value), vec![2, 1]);
    }

    #[test]
    fn equal_profit_ties_go_to_the_plan_closest_to_the_status_quo() {
        // revenue equals spend: every plan has profit zero, so nothing should move
        // (the review's repro: status quo [1, 1] became [0, 2])
        let cost = vec![5.0, 10.0, 15.0, 5.0, 10.0, 15.0];
        let value = cost.clone();
        let p = Problem::new(2, 3, cost, vec![true; 6], vec![1, 1], 20.0, 400).unwrap();
        assert_eq!(p.optimise(&value), vec![1, 1]);
        // and with one channel strictly better, only it moves
        let cost = vec![5.0, 10.0, 15.0, 5.0, 10.0, 15.0];
        let value = vec![5.0, 10.0, 15.0, 4.0, 10.0, 16.0];
        let p = Problem::new(2, 3, cost, vec![true; 6], vec![1, 1], 25.0, 500).unwrap();
        assert_eq!(p.optimise(&value), vec![1, 2]);
    }

    #[test]
    fn infeasible_cap_is_an_error_not_a_panic() {
        // both channels must spend at least 10 (level 0 not allowed): 20 > a cap of 15
        let cost = vec![0.0, 10.0, 20.0, 0.0, 10.0, 20.0];
        let allowed = vec![false, true, true, false, true, true];
        assert!(Problem::new(2, 3, cost.clone(), allowed.clone(), vec![1, 1], 15.0, 100).is_err());
        assert!(Problem::new(2, 3, cost, allowed, vec![1, 1], 20.0, 100).is_ok());
    }

    /// A small deterministic generator for the tests.
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn a_plan_never_spends_over_the_cap() {
        // the re-plan's grid (0.5x to 1.5x, steps about 19% apart) on many channels
        // at the default 500 steps, revenue rewarding growth: before D624 the
        // solver could spend up to 1.5 n_channels / units over the cap (2-3% at 13
        // channels), which the exam's 1% tolerance refuses
        let grid: Vec<f64> = vec![
            0.5,
            0.25 * 2f64.powf(5.0 / 4.0),
            0.25 * 2f64.powf(6.0 / 4.0),
            0.25 * 2f64.powf(7.0 / 4.0),
            1.0,
            0.25 * 2f64.powf(9.0 / 4.0),
            0.25 * 2f64.powf(10.0 / 4.0),
            1.5,
        ];
        let kn = grid.len();
        let mut seed = 624u64;
        let mut worst = 0.0f64;
        for trial in 0..400 {
            let m = 2 + trial % 13;
            let base: Vec<f64> = (0..m).map(|_| 1e3 + 1e6 * lcg(&mut seed)).collect();
            let cost: Vec<f64> = base
                .iter()
                .flat_map(|b| grid.iter().map(move |x| b * x))
                .collect();
            let value: Vec<f64> = base
                .iter()
                .flat_map(|b| {
                    let r = 0.5 + 3.0 * lcg(&mut seed);
                    let s = 0.2 + 2.0 * lcg(&mut seed);
                    grid.iter()
                        .map(move |x| r * b * (1.0 - (-s * x).exp()) / s)
                        .collect::<Vec<_>>()
                })
                .collect();
            let sq: f64 = base.iter().sum();
            // today's budget, and caps a little above and below it
            let cap = sq * [1.0, 1.0, 0.97, 1.03][trial % 4];
            let p = Problem::new(m, kn, cost, vec![true; m * kn], vec![4; m], cap, 500).unwrap();
            let d = p.optimise(&value);
            let over = p.spend(&d) / cap - 1.0;
            worst = worst.max(over);
            assert!(
                over <= 1e-9,
                "trial {trial}: {m} channels spend {over:e} over the cap"
            );
        }
        assert!(worst <= 1e-9);
    }

    #[test]
    fn the_status_quo_is_feasible_at_todays_spend_and_can_still_reallocate() {
        // cap = today's spend summed in another order (float noise either way)
        let base = [0.1, 0.2, 0.3, 1e6 / 3.0, 7.0 / 3.0];
        let grid = [0.5, 1.0, 1.5];
        let cost: Vec<f64> = base
            .iter()
            .flat_map(|b| grid.iter().map(move |x| b * x))
            .collect();
        let cap: f64 = base.iter().rev().sum();
        let value = cost.clone(); // nothing pays: keep the plan
        let p = Problem::new(5, 3, cost.clone(), vec![true; 15], vec![1; 5], cap, 500).unwrap();
        assert_eq!(p.optimise(&value), vec![1; 5]);
        // the big channel pays at 1.5x and a cap with room for it: it grows, within the cap
        let mut value = cost.clone();
        value[3 * 3 + 2] += 1e5;
        let p = Problem::new(5, 3, cost, vec![true; 15], vec![1; 5], cap * 1.6, 500).unwrap();
        let d = p.optimise(&value);
        assert_eq!(d[3], 2);
        assert!(p.spend(&d) <= cap * 1.6 * (1.0 + 1e-9));
    }

    #[test]
    fn a_cap_the_cheapest_plan_fits_is_never_refused() {
        // one channel at 1,000 on {0.5, 1}: the cheapest plan spends 500 and fits a cap
        // of 500.1, though its cut rounded up and the headroom rounded down don't
        let p = Problem::new(
            1,
            2,
            vec![500.0, 1000.0],
            vec![true; 2],
            vec![1],
            500.1,
            500,
        )
        .unwrap();
        assert_eq!(p.optimise(&[600.0, 2000.0]), vec![0]);
        assert!(
            Problem::new(
                1,
                2,
                vec![500.0, 1000.0],
                vec![true; 2],
                vec![1],
                499.0,
                500
            )
            .is_err()
        );
    }
}
