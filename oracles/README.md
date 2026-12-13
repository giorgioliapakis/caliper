# Oracles

Every Rust port must match a trusted reference before it replaces anything
(brief sections 6.2 and 8). This directory holds:

- `tolerances.toml`: the tolerance for each oracle. Tolerances are part of the
  test. Loosening one needs a `DECISIONS.md` entry that names the oracle; CI
  (`check_tolerances.py`) fails otherwise.
- `harness.py`: loading cached reference outputs and comparing them.
- `fixtures/<oracle>/`: small reference outputs, committed. Large ones live in
  object storage under `oracles/<oracle>/<engine-version>/<seed>.parquet` and
  are produced on Modal, never locally.
- `test_<oracle>.py`: the oracle tests themselves.

Reference outputs are produced by the reference implementation (arviz-stats,
Meridian, Stan via BridgeStan, Robyn, GeoLift...) and recorded with the
reference's version, so a change in the reference is visible.
