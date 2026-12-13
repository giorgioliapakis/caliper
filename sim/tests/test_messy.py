"""`caliper-sim export --messy` (D650): the messes are where the notes say, and the
validator flags the ones its checks can see."""

from __future__ import annotations

import json
from datetime import date

import yaml

from caliper.data import validate
from caliper_sim.serve import main


def test_messy_export_is_flagged(tmp_path, capsys) -> None:  # noqa: ANN001
    out = tmp_path / "messy"
    assert (
        main(["export", "--world", "us_dtc", "--messy", "--out", str(out), "--end", "2026-11-12"])
        == 0
    )
    info = json.loads(capsys.readouterr().out)
    messes = info["messes"]
    assert set(messes) == {
        "channel_off", "tracking_break", "spend_export_gap", "kpi_gaps", "control_outliers"
    }  # fmt: skip
    assert "Messes on purpose (D650)" in yaml.safe_load((out / "dataset.yaml").read_text())["notes"]

    report, _ = validate(out)
    assert report.ok, [f.as_dict() for f in report.errors]
    by = {}
    for f in report.findings:
        by.setdefault(f.code, []).append(f)
    gaps = {e["channel_id"]: e for f in by["W_DATA_CHANNEL_GAP"] for e in f.examples}
    # the real pause and the dropped rows look the same to the data: both are asked about
    off, hole = messes["channel_off"], messes["spend_export_gap"]
    assert gaps[off["channel_id"]]["first_day"] == off["start"]
    assert gaps[off["channel_id"]]["days"] == off["days"]
    assert gaps[hole["channel_id"]]["first_day"] == hole["start"]
    assert gaps[hole["channel_id"]]["days"] == hole["days"]
    (outl,) = by["W_DATA_CONTROL_OUTLIER"]
    assert outl.count == len(messes["control_outliers"]["cells"])
    assert by["W_DATA_KPI_UNOBSERVED"][0].count >= len(messes["kpi_gaps"]["geo_ids"]) * 10
    # the 25% tracking break inside a seasonal rise reads as about -18%: under the
    # level-shift check's bar. A known miss, documented in the skills (D650).
    assert "W_DATA_KPI_LEVEL_SHIFT" not in by
    assert date.fromisoformat(messes["tracking_break"]["start"]) > date.fromisoformat(off["end"])


def test_messy_needs_warts(tmp_path, capsys) -> None:  # noqa: ANN001
    import pytest

    with pytest.raises(SystemExit):
        main(["export", "--world", "us_dtc", "--messy", "--clean", "--out", str(tmp_path / "x")])
