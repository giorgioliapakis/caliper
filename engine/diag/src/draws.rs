//! Draw containers and the validity rules shared by every diagnostic.

use rayon::prelude::*;

/// Errors from building inputs. Diagnostics themselves never error: like the
/// references, they return NaN when a value can't be computed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum DiagError {
    #[error(
        "draws has {len} values but the shape is {n_chains} chains x {n_draws} draws x {n_params} params"
    )]
    Shape {
        len: usize,
        n_chains: usize,
        n_draws: usize,
        n_params: usize,
    },
    #[error("probability {0} is outside [0, 1]")]
    Prob(f64),
}

/// Borrowed draws of one parameter, row-major `chains × draws`
/// (`data[c * n_draws + d]`).
#[derive(Debug, Clone, Copy)]
pub struct Draws<'a> {
    data: &'a [f64],
    n_chains: usize,
    n_draws: usize,
}

impl<'a> Draws<'a> {
    pub fn new(data: &'a [f64], n_chains: usize, n_draws: usize) -> Result<Self, DiagError> {
        if n_chains.checked_mul(n_draws) != Some(data.len()) {
            return Err(DiagError::Shape {
                len: data.len(),
                n_chains,
                n_draws,
                n_params: 1,
            });
        }
        Ok(Self {
            data,
            n_chains,
            n_draws,
        })
    }

    pub fn data(&self) -> &'a [f64] {
        self.data
    }

    pub fn n_chains(&self) -> usize {
        self.n_chains
    }

    pub fn n_draws(&self) -> usize {
        self.n_draws
    }

    pub fn chain(&self, c: usize) -> &'a [f64] {
        &self.data[c * self.n_draws..(c + 1) * self.n_draws]
    }
}

/// Owned row-major matrix, used for split chains and transformed draws.
#[derive(Debug, Clone)]
pub(crate) struct Mat {
    pub data: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
}

impl Mat {
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn map(&self, f: impl Fn(f64) -> f64) -> Mat {
        Mat {
            data: self.data.iter().map(|&x| f(x)).collect(),
            rows: self.rows,
            cols: self.cols,
        }
    }
}

impl From<Draws<'_>> for Mat {
    fn from(d: Draws<'_>) -> Self {
        Mat {
            data: d.data.to_vec(),
            rows: d.n_chains,
            cols: d.n_draws,
        }
    }
}

/// Port of arviz-stats `stats_utils.not_valid` with `check_nan=True`:
/// true (so the diagnostic is NaN) when every value is NaN, any value is
/// NaN, there are fewer than `min_chains` chains, or fewer than 4 draws.
/// Infinite values are allowed, as in arviz-stats (posterior returns NA).
pub(crate) fn not_valid(d: Draws<'_>, min_chains: usize) -> bool {
    if d.data.is_empty() || d.data.iter().any(|x| x.is_nan()) {
        return true;
    }
    d.n_chains < min_chains || d.n_draws < 4
}

/// Split each chain in half and stack the halves (arviz `_split_chains`,
/// posterior `.split_chains`). With an odd number of draws the middle draw
/// is dropped.
pub(crate) fn split_chains(m: &Mat) -> Mat {
    let half = m.cols / 2;
    let mut data = Vec::with_capacity(2 * m.rows * half);
    for r in 0..m.rows {
        data.extend_from_slice(&m.row(r)[..half]);
    }
    for r in 0..m.rows {
        let row = m.row(r);
        data.extend_from_slice(&row[row.len() - half..]);
    }
    Mat {
        data,
        rows: 2 * m.rows,
        cols: half,
    }
}

/// Apply a per-parameter diagnostic to draws laid out as a row-major
/// `(chain, draw, param)` array (a numpy array of shape `(chain, draw, *shape)`
/// flattened over the trailing dimensions). Parameters run in parallel; the
/// result is identical to running them one by one.
pub fn per_param<T, F>(
    data: &[f64],
    n_chains: usize,
    n_draws: usize,
    n_params: usize,
    f: F,
) -> Result<Vec<T>, DiagError>
where
    T: Send,
    F: Fn(Draws<'_>) -> T + Sync,
{
    let expected = n_chains
        .checked_mul(n_draws)
        .and_then(|x| x.checked_mul(n_params));
    if expected != Some(data.len()) {
        return Err(DiagError::Shape {
            len: data.len(),
            n_chains,
            n_draws,
            n_params,
        });
    }
    if n_params == 1 {
        return Ok(vec![f(Draws::new(data, n_chains, n_draws)?)]);
    }
    let n = n_chains * n_draws;
    Ok((0..n_params)
        .into_par_iter()
        .map(|p| {
            let buf: Vec<f64> = (0..n).map(|i| data[i * n_params + p]).collect();
            f(Draws {
                data: &buf,
                n_chains,
                n_draws,
            })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_is_checked() {
        assert!(Draws::new(&[1.0, 2.0, 3.0], 2, 2).is_err());
        assert!(per_param(&[1.0; 12], 2, 3, 3, |_| 0.0).is_err());
    }

    #[test]
    fn split_drops_middle_draw() {
        let m = Mat {
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
            rows: 2,
            cols: 5,
        };
        let s = split_chains(&m);
        assert_eq!((s.rows, s.cols), (4, 2));
        assert_eq!(s.data, vec![1.0, 2.0, 10.0, 20.0, 4.0, 5.0, 40.0, 50.0]);
    }

    #[test]
    fn per_param_gathers_trailing_axis() {
        // shape (chain=2, draw=2, param=3)
        let data: Vec<f64> = (0..12).map(f64::from).collect();
        let out = per_param(&data, 2, 2, 3, |d| d.data().to_vec()).unwrap();
        assert_eq!(out[0], vec![0.0, 3.0, 6.0, 9.0]);
        assert_eq!(out[2], vec![2.0, 5.0, 8.0, 11.0]);
    }
}
