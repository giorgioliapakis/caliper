"""Causal specification multiverse, proper scoring rules, and bias-aware experiment ranking (D712)."""

from caliper.multiverse.scoring import (
    ChannelScore,
    crps_samples,
    evaluate_roi_posterior,
    winkler_interval_score,
)
from caliper.multiverse.stack import (
    ChannelSensitivity,
    MultiverseResult,
    default_multiverse_specs,
    rank_experiments_by_disagreement,
    run_multiverse,
)

__all__ = [
    "ChannelScore",
    "ChannelSensitivity",
    "MultiverseResult",
    "crps_samples",
    "default_multiverse_specs",
    "evaluate_roi_posterior",
    "rank_experiments_by_disagreement",
    "run_multiverse",
    "winkler_interval_score",
]
