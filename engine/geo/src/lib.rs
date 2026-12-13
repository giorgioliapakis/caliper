//! Geo experiment design and analysis for Caliper.
//!
//! * [`tbr`]: time-based regression readout with placebo intervals, the
//!   design-aware placebo MDE, out-of-sample R², slope similarity;
//! * [`design`]: the stratified (or random) design search, A/A and R²
//!   filters, budgets, ranking; holdback, go-dark and heavy-up cells, one or
//!   more cells against one control group;
//! * [`analysis`]: placebo generation and the multi-cell readout;
//! * [`classic`]: classic TBR with an analytic t interval;
//! * [`ratio`]: Caliper's ratio readout with a placebo-calibrated interval
//!   (no slope to flatten on noisy counts, D276);
//! * [`trimmed_match`]: the trimmed match estimator, geo pairing and
//!   balance tests;
//! * [`synth`]: augmented synthetic control (augsynth) and GeoLift's readout,
//!   power analysis and market selection (D430-D439);
//! * [`candidates`], [`cluster`], [`sobol`], [`quality`], [`special`]: the
//!   pieces.
//!
//! # Provenance and attribution
//!
//! * **meridian-geox 1.0.1** (<https://github.com/google/meridian-geox>),
//!   Copyright 2026 The Meridian GeoX Authors, Apache-2.0. [`tbr`],
//!   [`design`], [`analysis`], [`candidates`], [`cluster`] and [`quality`]
//!   are ports of `methodology/tbr.py`, `methodology/util.py`, `design.py`,
//!   `analysis.py`, `generate_candidates.py` and `data_quality.py`. It is the
//!   primary oracle.
//! * **jaxkd 0.1.2** (k-means++ and Lloyd steps, MIT) and **tslearn 0.9**
//!   (DTW, BSD-2-Clause), as meridian-geox calls them.
//! * **SciPy 1.18** `stats.qmc.Sobol` (BSD-3-Clause): [`sobol`].
//! * **matched_markets** (<https://github.com/google/matched_markets>,
//!   commit 5e3cd95), Copyright Google LLC, Apache-2.0: [`classic`] ports
//!   `methodology/tbr.py`. Second oracle for TBR.
//! * **google/trimmed_match** (<https://github.com/google/trimmed_match>,
//!   commit 0be8552), Copyright 2020 Google LLC, Apache-2.0:
//!   [`trimmed_match`] ports `core/estimator.cc`, `core/geox_data_util.cc`,
//!   `core/math_util.cc`, `estimator.py`, the post-analysis totals, geo
//!   pairing and the balance tests of `design/geo_assignment.py`.
//! * **GeoLift 2.7.5** (Meta, MIT) and **augsynth 0.2.0** (Eli Ben-Michael,
//!   MIT): [`synth`]; see its module documentation.
//! * **Cephes** `ndtri` (Stephen L. Moshier, BSD-3-Clause, as shipped in
//!   SciPy): the normal quantile in [`special`].
//!
//! See `NOTICE` at the repository root.
//!
//! # Random numbers
//!
//! The reference draws with JAX's PRNG and numpy; Caliper draws with
//! ChaCha8 streams keyed by the seed ([`rng`]). The oracle feeds the
//! reference's own random draws (Sobol scramble bits, permutations, k-means
//! starts, candidates, placebos) into the deterministic steps it covers
//! (Sobol sequences, stratified masks, clustering from given starts, the R²
//! screen, MDE, A/A, slope filter, ranking, placebo selection, the readout)
//! and requires agreement to floating-point rounding. Generated candidates
//! are compared in distribution (`oracles/test_geo.py`).
//!
//! # Plain-English glossary
//!
//! * **TBR (time-based regression)**: predict the treated geos from the
//!   control geos using the weeks before the test; the gap during the test
//!   is the effect.
//! * **MDE (minimum detectable effect)**: the smallest lift the design would
//!   detect with the chosen power (80% by default), as a share of the
//!   treated geos' sales.
//! * **A/A test**: run the readout on pre-test data, when nothing changed;
//!   a design that shows an "effect" there is rejected.
//! * **Placebo**: a fake treatment group drawn from control geos; its
//!   "effects" show how much the readout moves by chance.
//! * **Holdback / go-dark / heavy-up**: a planned campaign is not run in the
//!   treated geos / running ads are switched off there / extra spend there.

pub mod analysis;
pub mod candidates;
pub mod classic;
pub mod cluster;
pub mod design;
pub mod error;
pub mod panel;
pub mod quality;
pub mod ratio;
pub mod rng;
pub mod sobol;
pub mod special;
pub mod stats;
pub mod synth;
pub mod tbr;
pub mod trimmed_match;

pub use error::{GeoError, Result};
pub use panel::{Masks, Panel};
pub use tbr::{Estimate, ExperimentType, TestType};

/// Version of the geo engine's algorithms, recorded in run manifests.
pub const GEO_ENGINE_VERSION: &str = concat!(
    "caliper-geo ",
    env!("CARGO_PKG_VERSION"),
    " (meridian-geox 1.0.1)"
);
