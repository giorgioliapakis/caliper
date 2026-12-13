"""Value of information: which test to run, how big and how long (D350-D360).

Ranks candidate tests by how much they are expected to improve the budget decision
(expected value of sample information, net of the test's own cost), not by how much
they shrink an interval. The engine is `engine/voi` (Rust, `_caliper_engine.voi_*`);
this package builds its inputs from a fitted MMM and the brand's daily history and
phrases its outputs.

- `model`: the fit's posterior as response curves (`Draws`, `ResponseModel`);
- `decision`: the budget decision (`Decision`);
- `candidates`: candidate tests, where they run, what they'd measure and how noisily;
- `loop`: the window factor for growth-loop brands;
- `rank`: `recommend(...)`;
- `text`: plain-English sentences;
- `service`: `recommend_for_run(...)`, for the CLI, the MCP tool and replay.
"""

from caliper.voi.candidates import Candidate, Panel
from caliper.voi.decision import Decision
from caliper.voi.loop import Loop
from caliper.voi.model import Draws, ResponseModel, draws_from_fit
from caliper.voi.rank import Settings, recommend

__all__ = [
    "Candidate",
    "Decision",
    "Draws",
    "Loop",
    "Panel",
    "ResponseModel",
    "Settings",
    "draws_from_fit",
    "recommend",
]
