// Copyright 2026 The Meridian GeoX Authors (meridian-geox 1.0.1, Apache-2.0).
// Rust port: Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Dense geo panels and treatment masks.
//!
//! meridian-geox works on `(T, N)` arrays: dates down the rows, geos across
//! the columns, geos sorted by name. Group means sum geos at each date, so
//! [`Panel`] stores the same numbers geo-major (`data[g * n_time + t]`): one
//! contiguous time series per geo, which is what the sums walk.

use crate::error::{GeoError, Result};

/// A `(time, geo)` panel stored geo-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    n_time: usize,
    n_geo: usize,
    data: Vec<f64>,
}

impl Panel {
    /// From a row-major `(T, N)` buffer (the reference's layout).
    pub fn from_time_major(values: &[f64], n_time: usize, n_geo: usize) -> Result<Self> {
        if values.len() != n_time * n_geo {
            return Err(GeoError::Shape(format!(
                "panel has {} values, expected {n_time} x {n_geo}",
                values.len()
            )));
        }
        let mut data = vec![0.0; values.len()];
        for t in 0..n_time {
            for g in 0..n_geo {
                data[g * n_time + t] = values[t * n_geo + g];
            }
        }
        Ok(Self {
            n_time,
            n_geo,
            data,
        })
    }

    /// From a geo-major buffer: `values[g * n_time + t]`.
    pub fn from_geo_major(values: Vec<f64>, n_time: usize, n_geo: usize) -> Result<Self> {
        if values.len() != n_time * n_geo {
            return Err(GeoError::Shape(format!(
                "panel has {} values, expected {n_geo} x {n_time}",
                values.len()
            )));
        }
        Ok(Self {
            n_time,
            n_geo,
            data: values,
        })
    }

    pub fn n_time(&self) -> usize {
        self.n_time
    }

    pub fn n_geo(&self) -> usize {
        self.n_geo
    }

    /// One geo's time series.
    #[inline]
    pub fn geo(&self, g: usize) -> &[f64] {
        &self.data[g * self.n_time..(g + 1) * self.n_time]
    }

    #[inline]
    pub fn at(&self, t: usize, g: usize) -> f64 {
        self.data[g * self.n_time + t]
    }

    /// Dates `start..end`.
    pub fn time_slice(&self, start: usize, end: usize) -> Panel {
        assert!(
            start <= end && end <= self.n_time,
            "time slice out of range"
        );
        let n = end - start;
        let mut data = Vec::with_capacity(n * self.n_geo);
        for g in 0..self.n_geo {
            data.extend_from_slice(&self.geo(g)[start..end]);
        }
        Panel {
            n_time: n,
            n_geo: self.n_geo,
            data,
        }
    }

    /// The geos at `idx`, in that order.
    pub fn select_geos(&self, idx: &[usize]) -> Panel {
        let mut data = Vec::with_capacity(idx.len() * self.n_time);
        for &g in idx {
            data.extend_from_slice(self.geo(g));
        }
        Panel {
            n_time: self.n_time,
            n_geo: idx.len(),
            data,
        }
    }

    /// Stack `self` then `other` in time (same geos).
    pub fn concat_time(&self, other: &Panel) -> Result<Panel> {
        if self.n_geo != other.n_geo {
            return Err(GeoError::Shape("panels have different geos".into()));
        }
        let n = self.n_time + other.n_time;
        let mut data = Vec::with_capacity(n * self.n_geo);
        for g in 0..self.n_geo {
            data.extend_from_slice(self.geo(g));
            data.extend_from_slice(other.geo(g));
        }
        Ok(Panel {
            n_time: n,
            n_geo: self.n_geo,
            data,
        })
    }

    /// Total over all dates, per geo.
    pub fn geo_totals(&self) -> Vec<f64> {
        (0..self.n_geo).map(|g| self.geo(g).iter().sum()).collect()
    }

    /// Back to row-major `(T, N)`.
    pub fn to_time_major(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.data.len()];
        for g in 0..self.n_geo {
            for t in 0..self.n_time {
                out[t * self.n_geo + g] = self.data[g * self.n_time + t];
            }
        }
        out
    }
}

/// A batch of geo assignments, one row per design: `0` is control, `k >= 1`
/// is treatment cell `k` (the reference's integer masks).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Masks {
    n_geo: usize,
    data: Vec<u32>,
}

impl Masks {
    pub fn new(data: Vec<u32>, n_geo: usize) -> Result<Self> {
        if n_geo == 0 || !data.len().is_multiple_of(n_geo) {
            return Err(GeoError::Shape(format!(
                "{} mask values is not a multiple of {n_geo} geos",
                data.len()
            )));
        }
        Ok(Self { n_geo, data })
    }

    pub fn from_rows(rows: &[Vec<u32>], n_geo: usize) -> Result<Self> {
        let mut data = Vec::with_capacity(rows.len() * n_geo);
        for r in rows {
            if r.len() != n_geo {
                return Err(GeoError::Shape("mask rows differ in length".into()));
            }
            data.extend_from_slice(r);
        }
        Ok(Self { n_geo, data })
    }

    pub fn empty(n_geo: usize) -> Self {
        Self {
            n_geo,
            data: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.n_geo.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn n_geo(&self) -> usize {
        self.n_geo
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[u32] {
        &self.data[i * self.n_geo..(i + 1) * self.n_geo]
    }

    pub fn rows(&self) -> impl Iterator<Item = &[u32]> {
        self.data.chunks_exact(self.n_geo)
    }

    pub fn push(&mut self, row: &[u32]) {
        assert_eq!(row.len(), self.n_geo);
        self.data.extend_from_slice(row);
    }

    /// Rows at `idx`, in that order.
    pub fn select(&self, idx: &[usize]) -> Masks {
        let mut data = Vec::with_capacity(idx.len() * self.n_geo);
        for &i in idx {
            data.extend_from_slice(self.row(i));
        }
        Masks {
            n_geo: self.n_geo,
            data,
        }
    }

    pub fn truncate(&mut self, n: usize) {
        self.data.truncate(n * self.n_geo);
    }

    pub fn into_vec(self) -> Vec<u32> {
        self.data
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.data
    }
}

/// Group means of `panel` at every date: the control mean (`mask == 0`) and
/// one mean per entry of `cells`, plus the geo counts. Empty groups divide
/// by 1 (so their mean is 0), as `_compute_group_mean` does.
pub(crate) fn group_means(panel: &Panel, mask: &[u32], cells: &[u32]) -> GroupMeans {
    let t = panel.n_time();
    let k = cells.len();
    let mut control = vec![0.0; t];
    let mut treated = vec![0.0; t * k];
    let mut n_control = 0usize;
    let mut n_treated = vec![0usize; k];
    for (g, &c) in mask.iter().enumerate() {
        let series = panel.geo(g);
        if c == 0 {
            n_control += 1;
            for (a, &v) in control.iter_mut().zip(series) {
                *a += v;
            }
        } else if let Some(j) = cells.iter().position(|&x| x == c) {
            n_treated[j] += 1;
            for (a, &v) in treated[j * t..(j + 1) * t].iter_mut().zip(series) {
                *a += v;
            }
        }
    }
    let dc = (n_control as f64).max(1.0);
    control.iter_mut().for_each(|v| *v /= dc);
    for j in 0..k {
        let d = (n_treated[j] as f64).max(1.0);
        treated[j * t..(j + 1) * t].iter_mut().for_each(|v| *v /= d);
    }
    GroupMeans {
        n_time: t,
        control,
        treated,
        n_control,
        n_treated,
    }
}

pub(crate) struct GroupMeans {
    n_time: usize,
    pub control: Vec<f64>,
    treated: Vec<f64>,
    pub n_control: usize,
    pub n_treated: Vec<usize>,
}

impl GroupMeans {
    pub fn cell(&self, j: usize) -> &[f64] {
        &self.treated[j * self.n_time..(j + 1) * self.n_time]
    }
}

/// Mean over the geos where `select(g)` holds, at every date.
pub(crate) fn mean_where(panel: &Panel, select: impl Fn(usize) -> bool) -> (Vec<f64>, usize) {
    let mut out = vec![0.0; panel.n_time()];
    let mut n = 0usize;
    for g in 0..panel.n_geo() {
        if select(g) {
            n += 1;
            for (a, &v) in out.iter_mut().zip(panel.geo(g)) {
                *a += v;
            }
        }
    }
    let d = (n as f64).max(1.0);
    out.iter_mut().for_each(|v| *v /= d);
    (out, n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_round_trip_and_group_means() {
        // compute_group_mean test from meridian-geox tbr_test.py
        let tm = [10.0, 20.0, 30.0, 40.0, 15.0, 25.0, 35.0, 45.0];
        let p = Panel::from_time_major(&tm, 2, 4).unwrap();
        assert_eq!(p.to_time_major(), tm);
        let gm = group_means(&p, &[1, 0, 1, 0], &[1]);
        assert_eq!(gm.cell(0), &[20.0, 25.0]);
        assert_eq!(gm.control, vec![30.0, 35.0]);
        assert_eq!(p.time_slice(1, 2).geo(3), &[45.0]);
    }
}
