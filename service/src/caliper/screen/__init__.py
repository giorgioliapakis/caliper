"""Robyn-style screening (D150): search thousands of cheap ridge MMMs, keep
the Pareto fronts, hand the best to the Bayesian core.

    from caliper.screen import screen, to_model_specs
    result = screen(dataset, {"adstock": "geometric"}, iterations=2000, trials=5, seed=1)
    specs = to_model_specs(result, n=3)

The engine is `engine/screen` (Rust, a port of Robyn 3.12.1 and nevergrad
1.0.12, with a clean-room ridge; see NOTICE). `caliper screen --snapshot ...
--json` runs it from the command line.
"""

from caliper.contracts.screen import ScreenResult, ScreenSpace
from caliper.screen.data import Weekly, decompose, weekly
from caliper.screen.errors import ScreenError
from caliper.screen.service import experiments_for, kpi_for, screen, studies, to_model_specs

__all__ = [
    "ScreenError",
    "ScreenResult",
    "ScreenSpace",
    "Weekly",
    "decompose",
    "experiments_for",
    "kpi_for",
    "screen",
    "studies",
    "to_model_specs",
    "weekly",
]
