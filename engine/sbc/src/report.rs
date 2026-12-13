//! From ranks to a verdict per quantity, in plain English.
//!
//! Each quantity gets four tests (the ECDF band, chi-square, bias and dispersion,
//! see `uniformity`). They are combined into one p-value per quantity by Bonferroni
//! (4 x the smallest), and those are adjusted across the quantities of a family with
//! Holm, so "flagged" means: at the 5% level, the chance that any calibrated quantity
//! in the family is flagged is at most 5%. The direction of a failure (biased high or
//! low, too narrow or too wide) is read from the moment tests.

use serde::{Deserialize, Serialize};

use crate::SbcError;
use crate::uniformity::{
    ChiSquare, Coverage, DEFAULT_ECDF_SIMS, EcdfBand, EcdfResult, Moments, chi_square, coverage,
    default_bins, holm, moments,
};

/// Coverage levels reported.
pub const LEVELS: [f64; 4] = [0.5, 0.8, 0.9, 0.95];
/// Fewer replicates than this give no verdict.
pub const MIN_REPLICATES: usize = 20;
/// Above this share of inconclusive replicates (the sampler mixed too poorly to rank
/// the quantity), the quantity's verdict is inconclusive: leaving out that many fits,
/// chosen by how the data turned out, could itself bend the ranks.
pub const MAX_INCONCLUSIVE_SHARE: f64 = 0.2;

/// How the analysis runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AnalyzeOptions {
    /// Family-wise error rate for flagging.
    pub alpha: f64,
    pub ecdf_sims: usize,
    pub seed: u64,
    /// Chi-square bins (`None`: `default_bins`).
    pub bins: Option<usize>,
}

impl Default for AnalyzeOptions {
    fn default() -> Self {
        AnalyzeOptions {
            alpha: 0.05,
            ecdf_sims: DEFAULT_ECDF_SIMS,
            seed: 20_261_022,
            bins: None,
        }
    }
}

/// One quantity's ranks, with optional posterior and prior spreads for contraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantityRanks {
    pub name: String,
    pub ranks: Vec<usize>,
    /// Mean posterior variance over replicates, and the variance of the true values
    /// (the prior's spread), for posterior contraction. `None` where not known.
    #[serde(default)]
    pub mean_post_var: Option<f64>,
    #[serde(default)]
    pub prior_var: Option<f64>,
    /// Replicates left out because the rank was inconclusive (not in `ranks`).
    #[serde(default)]
    pub n_inconclusive: usize,
}

/// What a quantity's ranks say.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// No test flags it.
    Calibrated,
    /// The posterior sits too low: the truth tends to be above it.
    BiasedLow,
    /// The posterior sits too high.
    BiasedHigh,
    /// Ranks pile at both ends: the posterior is too narrow (overconfident).
    TooNarrow,
    /// Ranks pile in the middle: the posterior is too wide (underconfident).
    TooWide,
    /// Ranks aren't uniform, but neither in the mean nor the spread.
    OtherShape,
    /// Too few replicates to say.
    TooFew,
    /// Too many replicates whose fit mixed too poorly to rank it: neither pass nor fail.
    Inconclusive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantityReport {
    pub name: String,
    /// What the quantity is (roi, adstock, hill, baseline, noise, ...).
    pub group: String,
    /// Replicates ranked, and replicates left out as inconclusive.
    pub n: usize,
    pub n_inconclusive: usize,
    pub ecdf: EcdfResult,
    pub chi_square: ChiSquare,
    pub moments: Moments,
    pub coverage: Vec<Coverage>,
    /// 4 x the smallest of the four p-values (capped at 1).
    pub p_combined: f64,
    /// Holm-adjusted within its family.
    pub p_adjusted: f64,
    pub flagged: bool,
    pub verdict: Verdict,
    /// 1 - posterior variance / prior variance: 0 when the data teach nothing.
    pub contraction: Option<f64>,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub n_values: usize,
    pub alpha: f64,
    /// The ECDF band at `alpha` for each replicate count present.
    pub bands: Vec<EcdfBand>,
    pub quantities: Vec<QuantityReport>,
    /// Names flagged, in the order given.
    pub flagged: Vec<String>,
    pub summary: Vec<String>,
}

/// The group a quantity name belongs to.
pub fn group_of(name: &str) -> &'static str {
    let head = name.split('.').next().unwrap_or(name);
    match head {
        "roi_m" | "roi" => "roi",
        "mroi" => "mroi",
        "alpha_m" => "adstock",
        "ec_m" => "hill",
        "knot_values" | "tau_g_excl_baseline" | "baseline" => "baseline",
        "sigma" | "dispersion" => "noise",
        "eta_m" | "beta_gm_dev" => "media_geo",
        "gamma_c" | "xi_c" | "gamma_gc_dev" => "controls",
        "log_lik" | "log_joint" => "test_quantity",
        _ => "other",
    }
}

/// The headline family: what a marketer reads (ROI, mROI, adstock, Hill, the baseline
/// level, noise, the test quantities).
pub fn is_headline(name: &str) -> bool {
    matches!(
        group_of(name),
        "roi" | "mroi" | "adstock" | "hill" | "noise" | "test_quantity"
    ) || name == "baseline"
}

fn label(name: &str) -> String {
    let mut parts = name.split('.');
    let head = parts.next().unwrap_or(name);
    let idx: Vec<&str> = parts.collect();
    let what = match head {
        "roi_m" | "roi" => "ROI",
        "mroi" => "marginal ROI",
        "alpha_m" => "adstock decay",
        "ec_m" => "Hill half-saturation",
        "sigma" => "noise (residual sd)",
        "dispersion" => "count overdispersion",
        "baseline" => "baseline level",
        "log_lik" => "log-likelihood of the data",
        "log_joint" => "joint log density",
        "knot_values" => "baseline knot",
        "tau_g_excl_baseline" => "geo intercept",
        "eta_m" => "geo spread of media effect",
        "beta_gm_dev" => "geo media deviation",
        "gamma_c" => "control effect",
        "xi_c" => "geo spread of control effect",
        "gamma_gc_dev" => "geo control deviation",
        _ => head,
    };
    match idx.as_slice() {
        [] => what.to_string(),
        [m] if matches!(
            head,
            "roi_m" | "roi" | "mroi" | "alpha_m" | "ec_m" | "eta_m"
        ) =>
        {
            format!("{what}, channel {m}")
        }
        v => format!("{what} {}", v.join(".")),
    }
}

fn sentence(
    name: &str,
    v: Verdict,
    m: &Moments,
    cov90: Option<&Coverage>,
    contraction: Option<f64>,
    (n, n_inc): (usize, usize),
) -> String {
    let what = label(name);
    let cov = cov90
        .map(|c| {
            format!(
                " Its 90% intervals held the truth {:.0}% of the time ({:.0}-{:.0}%).",
                100.0 * c.observed,
                100.0 * c.low,
                100.0 * c.high
            )
        })
        .unwrap_or_default();
    let body = match v {
        Verdict::Calibrated => format!("{what}: calibrated, no test flags it."),
        Verdict::BiasedLow => format!(
            "{what}: biased low. The truth sits above the posterior more often than it should (mean rank {:.2}, 0.50 if calibrated).",
            m.mean_rank
        ),
        Verdict::BiasedHigh => format!(
            "{what}: biased high. The truth sits below the posterior more often than it should (mean rank {:.2}, 0.50 if calibrated).",
            m.mean_rank
        ),
        Verdict::TooNarrow => format!(
            "{what}: posterior too narrow (overconfident). The truth lands in the tails too often (spread {:.2}x the calibrated value).",
            m.spread_ratio
        ),
        Verdict::TooWide => format!(
            "{what}: posterior too wide (underconfident). The truth lands near the middle too often (spread {:.2}x the calibrated value).",
            m.spread_ratio
        ),
        Verdict::OtherShape => {
            format!("{what}: ranks aren't uniform, though neither the mean nor the spread is off.")
        }
        Verdict::TooFew => format!("{what}: too few replicates to judge."),
        Verdict::Inconclusive => format!(
            "{what}: inconclusive. In {n_inc} of {} replicates the sampler mixed too poorly to rank it (ESS below the ranked draws).",
            n + n_inc
        ),
    };
    let left_out = if n_inc > 0 && v != Verdict::Inconclusive {
        format!(
            " {n_inc} of {} replicates were inconclusive and left out.",
            n + n_inc
        )
    } else {
        String::new()
    };
    let weak = match contraction {
        Some(c) if c < 0.1 && !matches!(v, Verdict::TooFew | Verdict::Inconclusive) => {
            " The data barely move it from the prior, so a pass here says little."
        }
        _ => "",
    };
    format!("{body}{cov}{left_out}{weak}")
}

fn classify(flagged: bool, m: &Moments, alpha: f64) -> Verdict {
    if !flagged {
        return Verdict::Calibrated;
    }
    // Direction: the stronger of the two moment departures that is itself notable.
    let bias = m.bias_p < alpha;
    let disp = m.dispersion_p < alpha;
    if bias && (!disp || m.bias_z.abs() >= m.dispersion_z.abs()) {
        if m.bias_z > 0.0 {
            Verdict::BiasedLow
        } else {
            Verdict::BiasedHigh
        }
    } else if disp {
        if m.dispersion_z > 0.0 {
            Verdict::TooNarrow
        } else {
            Verdict::TooWide
        }
    } else {
        Verdict::OtherShape
    }
}

/// Analyse ranks (each in `0..n_values`). Holm runs over the headline quantities as one
/// family and over the rest as another, so adding many nuisance parameters doesn't
/// dilute the headline.
pub fn analyze(
    quantities: &[QuantityRanks],
    n_values: usize,
    opts: &AnalyzeOptions,
) -> Result<Report, SbcError> {
    let mut bands: Vec<EcdfBand> = Vec::new();
    let mut prelim = Vec::with_capacity(quantities.len());
    for q in quantities {
        let n = q.ranks.len();
        if n == 0 && q.n_inconclusive == 0 {
            return Err(SbcError::Invalid(format!("{}: no ranks", q.name)));
        }
        if n == 0 {
            // every replicate inconclusive: nothing to test (NaN reads as null in JSON)
            prelim.push((
                q,
                nothing::ecdf(),
                nothing::chi(),
                nothing::moments(),
                vec![],
                1.0,
                None,
            ));
            continue;
        }
        if !bands.iter().any(|b| b.n == n) {
            bands.push(EcdfBand::new(
                n,
                n_values,
                opts.alpha,
                opts.ecdf_sims,
                opts.seed,
            )?);
        }
        let band = bands.iter().find(|b| b.n == n).expect("just added");
        let ecdf = band.test(&q.ranks)?;
        let bins = opts.bins.unwrap_or_else(|| default_bins(n, n_values));
        let chi = chi_square(&q.ranks, n_values, bins.min(n_values))?;
        let mo = moments(&q.ranks, n_values)?;
        let cov = LEVELS
            .iter()
            .map(|&l| coverage(&q.ranks, n_values, l))
            .collect::<Result<Vec<_>, _>>()?;
        let p_min = ecdf
            .p_value
            .min(chi.p_value)
            .min(mo.bias_p)
            .min(mo.dispersion_p);
        let contraction = match (q.mean_post_var, q.prior_var) {
            (Some(pv), Some(v)) if v > 0.0 && pv.is_finite() => Some(1.0 - pv / v),
            _ => None,
        };
        prelim.push((q, ecdf, chi, mo, cov, (4.0 * p_min).min(1.0), contraction));
    }
    let mut adjusted = vec![1.0; prelim.len()];
    for headline in [true, false] {
        let idx: Vec<usize> = (0..prelim.len())
            .filter(|&i| is_headline(&prelim[i].0.name) == headline)
            .collect();
        let ps: Vec<f64> = idx.iter().map(|&i| prelim[i].5).collect();
        for (k, a) in holm(&ps).into_iter().enumerate() {
            adjusted[idx[k]] = a;
        }
    }
    let mut out = Vec::with_capacity(prelim.len());
    let mut flagged_names = Vec::new();
    for (i, (q, ecdf, chi, mo, cov, pc, contraction)) in prelim.into_iter().enumerate() {
        let n = q.ranks.len();
        let n_inc = q.n_inconclusive;
        let inconclusive = n_inc as f64 > MAX_INCONCLUSIVE_SHARE * (n + n_inc) as f64;
        let flagged = !inconclusive && n >= MIN_REPLICATES && adjusted[i] < opts.alpha;
        let verdict = if inconclusive {
            Verdict::Inconclusive
        } else if n < MIN_REPLICATES {
            Verdict::TooFew
        } else {
            classify(flagged, &mo, opts.alpha)
        };
        if flagged {
            flagged_names.push(q.name.clone());
        }
        let cov90 = cov.iter().find(|c| (c.level - 0.9).abs() < 1e-9);
        out.push(QuantityReport {
            name: q.name.clone(),
            group: group_of(&q.name).to_string(),
            n,
            n_inconclusive: n_inc,
            summary: sentence(&q.name, verdict, &mo, cov90, contraction, (n, n_inc)),
            ecdf,
            chi_square: chi,
            moments: mo,
            coverage: cov,
            p_combined: pc,
            p_adjusted: adjusted[i],
            flagged,
            verdict,
            contraction,
        });
    }
    let summary = overall(&out, opts.alpha);
    Ok(Report {
        n_values,
        alpha: opts.alpha,
        bands,
        quantities: out,
        flagged: flagged_names,
        summary,
    })
}

/// Placeholders for a quantity with no conclusive ranks.
mod nothing {
    use crate::uniformity::{ChiSquare, EcdfResult, Moments};

    pub fn ecdf() -> EcdfResult {
        EcdfResult {
            diff: vec![],
            outside: vec![],
            min_tail: f64::NAN,
            p_value: f64::NAN,
        }
    }

    pub fn chi() -> ChiSquare {
        ChiSquare {
            bins: 0,
            statistic: f64::NAN,
            df: 0,
            p_value: f64::NAN,
        }
    }

    pub fn moments() -> Moments {
        Moments {
            mean_rank: f64::NAN,
            bias_z: f64::NAN,
            bias_p: f64::NAN,
            spread_ratio: f64::NAN,
            dispersion_z: f64::NAN,
            dispersion_p: f64::NAN,
        }
    }
}

fn overall(qs: &[QuantityReport], alpha: f64) -> Vec<String> {
    let mut s = Vec::new();
    let head: Vec<&QuantityReport> = qs.iter().filter(|q| is_headline(&q.name)).collect();
    let n = qs.iter().map(|q| q.n).max().unwrap_or(0);
    let total = qs.iter().map(|q| q.n + q.n_inconclusive).max().unwrap_or(0);
    if !head.is_empty() && head.iter().all(|q| q.verdict == Verdict::Inconclusive) {
        s.push(format!(
            "Every headline quantity is inconclusive across {total} replicates: the fits mixed too poorly to rank."
        ));
        return s;
    }
    if n < MIN_REPLICATES {
        s.push(format!(
            "Only {n} replicates: too few to judge calibration (at least {MIN_REPLICATES})."
        ));
        return s;
    }
    let bad: Vec<&&QuantityReport> = head.iter().filter(|q| q.flagged).collect();
    if bad.is_empty() && head.iter().any(|q| q.verdict == Verdict::Inconclusive) {
        s.push(format!(
            "No headline quantity is flagged across {n} replicates (family-wise level {:.0}%), \
             but some are inconclusive (below): calibration is shown only for the rest.",
            alpha * 100.0
        ));
    } else if bad.is_empty() {
        s.push(format!(
            "No headline quantity is flagged across {n} replicates (family-wise level {:.0}%): \
             when the model is right, its posterior is calibrated for ROI, adstock, Hill, \
             baseline and noise.",
            alpha * 100.0
        ));
    } else {
        s.push(format!(
            "{} of {} headline quantities are flagged across {n} replicates:",
            bad.len(),
            head.len()
        ));
        for q in bad {
            s.push(format!("- {}", q.summary));
        }
    }
    let inc: Vec<&&QuantityReport> = head
        .iter()
        .filter(|q| q.verdict == Verdict::Inconclusive)
        .collect();
    if !inc.is_empty() {
        s.push(format!(
            "{} headline quantities are inconclusive (more than {:.0}% of fits mixed too poorly to rank them).",
            inc.len(),
            100.0 * MAX_INCONCLUSIVE_SHARE
        ));
    }
    let left: usize = head.iter().map(|q| q.n_inconclusive).max().unwrap_or(0);
    if left > 0 {
        s.push(format!(
            "Ranks need effective draws: up to {left} replicates per headline quantity were inconclusive (ESS below the ranked draws) and left out."
        ));
    }
    let rest_bad = qs
        .iter()
        .filter(|q| !is_headline(&q.name) && q.flagged)
        .count();
    let rest = qs.iter().filter(|q| !is_headline(&q.name)).count();
    if rest > 0 {
        s.push(format!(
            "Other parameters: {rest_bad} of {rest} flagged (a separate family)."
        ));
    }
    let roi90: Vec<f64> = head
        .iter()
        .filter(|q| q.group == "roi")
        .filter_map(|q| q.coverage.iter().find(|c| (c.level - 0.9).abs() < 1e-9))
        .map(|c| c.observed)
        .collect();
    if !roi90.is_empty() {
        let mean = roi90.iter().sum::<f64>() / roi90.len() as f64;
        s.push(format!(
            "ROI: nominal 90% intervals held the truth {:.0}% of the time on average over channels.",
            100.0 * mean
        ));
    }
    s
}
