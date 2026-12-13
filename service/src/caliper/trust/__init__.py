"""The trust report (brief 6.3, roadmap Wave 4 item 8, D500-D519).

Per claim (a channel's ROI and the contribution it implies) it checks:

- **robustness**: the claim refitted under other reasonable specs (`checks.ensemble_members`),
  with stacking weights;
- **recoverability**: how well ROI was recovered on simulated brands like this one (the
  converge study's eval worlds and SBC, `recover`), and whether this channel's own data
  can teach the model (readiness: variation, demand-following, detectability);
- **backtests**: refits on rolling origins, forecasting held-out weeks against a simple
  seasonal baseline, and how far the claim drifts;
- **influence**: single weeks (Pareto-smoothed leave-one-out), the largest region (a
  refit without it) and other channels (collinearity and lockstep);
- **agreement** with geo tests on the channel.

`grade` turns the checks into an A-D grade with a one-sentence reason, from thresholds
fixed on dev worlds (D503-D504). Decision-ready (D191, D309) is reported beside it and
not changed by it. `report.build` is the one computation; `service` records it as a run.
"""

from caliper.trust.report import Options, build, refused

__all__ = ["Options", "build", "refused"]
