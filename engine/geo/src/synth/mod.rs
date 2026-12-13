// Copyright 2026 the Caliper authors. Licensed under Apache-2.0.
//
//! Augmented synthetic control and GeoLift's power analysis and market selection
//! (M-R port 8, DECISIONS D430-D439).
//!
//! * [`ascm`]: augsynth's single augmented synthetic control (SCM weights on the
//!   simplex, optional ridge augmentation with cross-validated lambda, unit fixed
//!   effects), as GeoLift calls it;
//! * [`inference`]: the conformal p-value and intervals and jackknife+, as augsynth
//!   and GeoLift publish them;
//! * [`geolift`]: GeoLift's readout (`GeoLift()`);
//! * [`market`]: GeoLift's power simulations, `GeoLiftPower` and
//!   `GeoLiftMarketSelection`;
//! * [`qp`], [`linalg`]: the simplex least squares solver and small numerics.
//!
//! # Provenance and attribution
//!
//! * **GeoLift 2.7.5** (<https://github.com/facebookincubator/GeoLift>, commit
//!   db34ea4), Copyright (c) Meta Platforms, Inc. and its affiliates, MIT licence:
//!   [`geolift`] and [`market`] port `R/post_test_analysis.R` (`GeoLift`,
//!   `ConfIntervals`), `R/pre_test_power.R` and `R/auxiliary.R`.
//! * **augsynth 0.2.0** (<https://github.com/ebenmichael/augsynth>, commit 65c5a6f),
//!   Copyright (c) 2018 Elijahu Ben-Michael, MIT licence: [`ascm`], [`qp`] and
//!   [`inference`] port `R/augsynth.R`, `R/fit_synth.R`, `R/ridge.R`,
//!   `R/ridge_lambda.R`, `R/format.R` and `R/inference.R`.
//!
//! Both run as black-box oracles on Modal only (`oracles/test_geolift.py`). See
//! `NOTICE` at the repository root.
//!
//! # Plain-English glossary
//!
//! * **Synthetic control**: a weighted mix of the untreated geos that tracks the
//!   treated geos before the test; during the test it stands in for what the
//!   treated geos would have done.
//! * **Ridge augmentation**: a correction for the part of the treated geos' history
//!   the weighted mix can't match, from a penalised regression on the control geos.
//! * **Scaled L2 imbalance**: how far the mix is from the treated geos before the
//!   test, relative to an equal-weights mix (0 is a perfect match, 1 no better).
//! * **Conformal p-value**: refit as if the effect were zero and ask how unusual
//!   the test period's errors are among reshuffled periods.

pub mod ascm;
pub mod geolift;
pub mod inference;
pub mod linalg;
pub mod market;
pub mod nf;
pub mod qp;
pub mod sdid;

pub use ascm::{Ascm, AscmConfig, Progfunc};
pub use geolift::{GeoLiftConfig, GeoLiftReadout, IntervalMethod, StatTest, geolift};
pub use inference::{Permutation, Statistic};
pub use market::{
    BestMarket, MarketSelection, MarketSelectionConfig, Markets, PowerConfig, PowerRow, PowerSim,
    geolift_power, market_selection,
};
pub use sdid::{SdidReadout, synthdid_readout};
