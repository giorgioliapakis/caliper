"""`caliper check`: later data against the KPI forecasts in predictions.json (queue item 8,
step 4b; D694).

A KPI forecast states the brand's national KPI summed over a dated window, under a plan
(today's spend held flat, or the suggested shift), with 80% and 90% ranges. Once the
brand's data covers the window, this module adds up the KPI the data reports over it (every
region, every day; an unobserved region-day leaves the sum unknown, never zero: D111),
says which ranges held, and compares the spend that actually ran with the spend each
forecast assumed: a forecast is judged as a forecast of what happened only when its plan is
the spend that ran (`plan_ran`). The suggested shift's own profit prediction can't be
checked this way (a brand sees only one of the two worlds) and is left alone.

Results go into a ledger (checks.json): one entry per forecast, the latest check of each,
and a count of how often the ranges held. Pure functions of the files; no database (the
`--as-run` re-forecast, D695, is made in `service.as_run_for_sets` and passed in).
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np

from caliper.contracts.forecast import CheckLedger, Predictions

#: spend counts as a forecast's plan when the total is within this share of the assumed
#: total ...
TOTAL_TOLERANCE = 0.15
#: ... and the channel mix within this distance (half the L1 distance between shares)
MIX_TOLERANCE = 0.10
LEDGER_NAME = "checks.json"
LEVELS = ("0.8", "0.9")


class CheckError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.hint = code, hint


# --- reading -------------------------------------------------------------------------------


def prediction_files(path: Path) -> list[Path]:
    """The predictions files at `path`: the file itself, or a report folder's
    predictions.json and its dated copies under predictions/."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise CheckError("E_CHECK_PREDICTIONS", f"{path} doesn't exist.")
    out = sorted((path / "predictions").glob("*.json")) if (path / "predictions").is_dir() else []
    if (path / "predictions.json").is_file():
        out.append(path / "predictions.json")
    if not out:
        raise CheckError(
            "E_CHECK_PREDICTIONS",
            f"No predictions.json or predictions/*.json in {path}.",
            hint="Pass the folder `caliper report` wrote to, or a file from `caliper forecast --out`.",
        )
    return out


def read_predictions(files: list[Path], skipped: list[str] | None = None) -> list[Predictions]:
    """Each set once (a report keeps the latest as predictions.json and a dated copy). With
    `skipped`, files that aren't predictions are listed there instead of failing (a folder
    may hold other JSON)."""
    seen: dict[str, Predictions] = {}
    for f in files:
        try:
            p = Predictions.model_validate_json(f.read_text())
        except ValueError as exc:
            if skipped is not None:
                skipped.append(str(f))
                continue
            raise CheckError(
                "E_CHECK_PREDICTIONS",
                f"{f} isn't a predictions file: {str(exc).splitlines()[0]}",
                hint="Pass predictions.json from `caliper report` or `caliper forecast --out`.",
            ) from exc
        seen.setdefault(_set_key(p), p)
    return list(seen.values())


def default_ledger(path: Path) -> Path:
    """checks.json in the report folder (a file under predictions/ belongs to the folder
    above it)."""
    d = path if path.is_dir() else path.parent
    if path.is_file() and d.name == "predictions":
        d = d.parent
    return d / LEDGER_NAME


def _set_key(p: Predictions) -> str:
    return p.forecast_run_id or f"{p.advice_run_id}@{p.issued_on}"


# --- the later data ------------------------------------------------------------------------


class Later:
    """The later dataset's daily national KPI and spend, from the input contract."""

    def __init__(self, ds: Any, kpi: str) -> None:
        self.kpi = kpi
        self.dates: list[dt.date] = list(ds.dates)
        self.channels: list[str] = list(ds.channels)
        obs = (
            np.asarray(ds.kpi_observed, bool)
            if ds.kpi_observed is not None
            else np.ones(np.shape(ds.kpi), bool)
        )
        k = np.asarray(ds.kpi, float)
        obs = obs & np.isfinite(k)
        self.kpi_day = np.where(obs, k, 0.0).sum(axis=0)  # (T,)
        self.observed = obs  # (G, T)
        self.spend = np.asarray(ds.spend, float)  # (G, T, C)
        self.spend_day = self.spend.sum(axis=0)  # (T, C)
        self.geo_names: list[str] = list(ds.geos)
        self.geos = len(ds.geos)

    @property
    def start(self) -> dt.date | None:
        return self.dates[0] if self.dates else None

    @property
    def end(self) -> dt.date | None:
        return self.dates[-1] if self.dates else None


def read_later(source: Path, kpi: str) -> tuple[Later, list[dict]]:
    """(the later data, its validator's warnings). Raises CheckError on a dataset with errors
    or another KPI."""
    from caliper.data import to_dataset, validate

    report, src = validate(source)
    if not report.ok:
        first = next((f for f in report.findings if f.severity == "error"), None)
        raise CheckError(
            "E_CHECK_DATA",
            f"{source} has data errors"
            + (f" ({first.code}: {first.message})" if first is not None else "")
            + "; fix them before checking predictions against it.",
            hint=f"caliper data validate {source} --json",
        )
    if src.manifest.kpi.name != kpi:
        raise CheckError(
            "E_CHECK_KPI",
            f"The predictions are about {kpi!r} but {source}'s KPI is {src.manifest.kpi.name!r}.",
            hint="Check the predictions against data with the same KPI.",
        )
    ds = to_dataset(src, src.manifest)
    warns = [
        {"code": f.code, "message": f.message} for f in report.findings if f.severity == "warning"
    ]
    return Later(ds, kpi), warns


# --- scoring -------------------------------------------------------------------------------


def spend_match(actual: dict[str, float], assumed: dict[str, float]) -> dict:
    a_tot, p_tot = sum(actual.values()), sum(assumed.values())
    if p_tot <= 0:
        total, mix = None, None
    else:
        total = a_tot / p_tot - 1
        chans = sorted(set(actual) | set(assumed))
        mix = (
            0.5 * sum(abs(actual.get(c, 0.0) / a_tot - assumed.get(c, 0.0) / p_tot) for c in chans)
            if a_tot > 0
            else 1.0
        )
    close = (
        total is not None
        and mix is not None
        and abs(total) <= TOTAL_TOLERANCE
        and mix <= MIX_TOLERANCE
    )
    return {
        "actual": actual,
        "assumed": dict(assumed),
        "unassumed": sorted(c for c, v in actual.items() if v > 0 and c not in assumed),
        "total_change": total,
        "mix_distance": mix,
        "close": bool(close),
    }


def _distance(m: dict) -> float:
    if m["total_change"] is None:
        return math.inf
    return abs(m["total_change"]) + m["mix_distance"]


def check_set(
    p: Predictions, later: Later, checked_on: str, as_run: dict | None = None
) -> list[dict]:
    """Every KPI forecast of one predictions set against the later data (CheckEntry dicts),
    and `as_run`, the set's re-forecast under the spend that ran (KpiForecast JSON, from
    `service.as_run_for_sets`; D695), if given."""
    from caliper.contracts.forecast import KpiForecast

    out = []
    extra = [KpiForecast.model_validate(as_run)] if as_run is not None else []
    for f in [*p.kpi_forecasts, *extra]:
        lo = dt.date.fromisoformat(f.window.first_day)
        hi = dt.date.fromisoformat(f.window.last_day)
        e: dict[str, Any] = {
            "key": f"{_set_key(p)}/{f.id}",
            "prediction_id": f.id,
            "plan": f.plan,
            "forecast_run_id": p.forecast_run_id,
            "advice_run_id": p.advice_run_id,
            "issued_on": p.issued_on,
            "window": f.window.model_dump(),
            "kpi": f.kpi,
            "median": f.median,
            "ranges": f.ranges,
            "data_end": later.end.isoformat() if later.end else "",
            "observed_share": None,
            "actual": None,
            "held": None,
            "side": None,
            "log_error": None,
            "spend": None,
            "plan_ran": None,
            "fit_converged": p.fit_converged,
            "checked_on": checked_on,
        }
        if later.start is None or later.start > lo:
            e["status"] = "not_covered"
        elif later.end < hi:
            e["status"] = "pending"
        else:
            i0, i1 = later.dates.index(lo), later.dates.index(hi) + 1
            share = float(later.observed[:, i0:i1].mean()) if later.geos else 0.0
            e["observed_share"] = share
            spent = later.spend_day[i0:i1].sum(axis=0)
            e["spend"] = spend_match(
                {c: float(spent[j]) for j, c in enumerate(later.channels)}, f.spend
            )
            if share < 1.0:
                e["status"] = "incomplete"
            else:
                a = float(later.kpi_day[i0:i1].sum())
                r90 = f.ranges.get("0.9")
                e.update(
                    status="scored",
                    actual=a,
                    held={
                        lv: bool(f.ranges[lv][0] <= a <= f.ranges[lv][1])
                        for lv in LEVELS
                        if lv in f.ranges
                    },
                    side=None
                    if r90 is None
                    else "below"
                    if a < r90[0]
                    else "above"
                    if a > r90[1]
                    else "inside",
                    log_error=float(np.log(a / f.median)) if a > 0 and f.median > 0 else None,
                )
        out.append(e)
    # the forecast of what happened: the plan closest to the spend that ran, if close; the
    # re-forecast's plan is the spend that ran on the fit's regions and channels, so it
    # counts unless spend the fit doesn't see (other channels, new regions) moves it
    known = [e for e in out if e["spend"] is not None and e["plan"] != "as_run"]
    if known:
        best = min(known, key=lambda e: _distance(e["spend"]))
        for e in known:
            e["plan_ran"] = e is best and e["spend"]["close"]
    for e in out:
        if e["plan"] == "as_run" and e["spend"] is not None:
            e["plan_ran"] = e["spend"]["close"]
    return out


def counted(entries: list[dict]) -> list[dict]:
    """The scored forecasts that count, at most one per predictions set. A set's scored
    re-forecast under the spend that ran (as_run) decides it when it was checked on the
    same data as the set's other forecasts: it counts if its spend is the spend that ran,
    and nothing else from the set does. An as-run entry from older data than the set's
    latest check is stale and ignored. Otherwise the plan that ran counts (D694)."""
    by: dict[str, list[dict]] = {}
    for e in entries:
        by.setdefault(e["key"].rsplit("/", 1)[0], []).append(e)
    out = []
    for es in by.values():
        newest = max(e["data_end"] for e in es)
        ar = [
            e
            for e in es
            if e["plan"] == "as_run" and e["status"] == "scored" and e["data_end"] == newest
        ]
        if ar:
            out.extend(ar[:1] if ar[0]["plan_ran"] else [])
            continue
        ran = [e for e in es if e["plan"] != "as_run" and e["status"] == "scored" and e["plan_ran"]]
        out.extend(ran[:1])
    return out


def separate_windows(entries: list[dict]) -> int:
    """The most windows among `entries` that don't overlap (greedy by end day): how many
    roughly separate outcomes the score rests on."""
    n, end = 0, ""
    for e in sorted(entries, key=lambda e: e["window"]["last_day"]):
        if e["window"]["first_day"] > end:
            n, end = n + 1, e["window"]["last_day"]
    return n


def summarise(entries: list[dict]) -> dict:
    scored = [e for e in entries if e["status"] == "scored"]
    ran = counted(entries)
    held = {lv: sum(1 for e in ran if (e["held"] or {}).get(lv)) for lv in LEVELS}
    n = {
        s: sum(1 for e in entries if e["status"] == s)
        for s in ("pending", "incomplete", "not_covered")
    }
    windows = separate_windows(ran)
    if ran:
        sentence = (
            f"{len(ran)} forecast{'s' if len(ran) != 1 else ''} of the spend that ran checked "
            f"({windows} separate window{'s' if windows != 1 else ''}): the 80% range "
            f"held {held['0.8']} ({held['0.8'] / len(ran):.0%}), the 90% range "
            f"{held['0.9']} ({held['0.9'] / len(ran):.0%})."
        )
        if windows < 10:
            sentence += (
                " Too few separate windows to say whether the ranges are right for this "
                "brand (forecasts whose windows overlap share most of one outcome)."
            )
    elif scored:
        sentence = (
            f"{len(scored)} forecast{'s' if len(scored) != 1 else ''} scored, none for a plan "
            "that ran (the spend differed from every plan forecast)."
        )
    elif n["incomplete"]:
        sentence = "Nothing scored yet: the KPI is missing on some days of every covered window."
    else:
        sentence = "Nothing scored yet: no forecast's window is covered by the data."
    if n["pending"]:
        sentence += f" {n['pending']} still waiting for data."
    return {
        "scored": len(scored),
        "plan_ran": len(ran),
        "separate_windows": windows,
        "held": held,
        **n,
        "sentence": sentence,
    }


def merge(old: CheckLedger | None, new: list[dict]) -> dict:
    """The ledger with `new` entries replacing earlier checks of the same forecasts, except
    that data not reaching a window (pending, not covered) doesn't undo an earlier score; a
    revised dataset that leaves the window incomplete does."""
    by = {e.key: e.model_dump(mode="json") for e in (old.entries if old else [])}
    for e in new:
        prev = by.get(e["key"])
        if (
            prev is not None
            and prev["status"] == "scored"
            and e["status"] in ("pending", "not_covered")
        ):
            continue
        by[e["key"]] = e
    entries = sorted(by.values(), key=lambda e: (e["issued_on"], e["key"]))
    led = {
        "tolerances": {"total_change": TOTAL_TOLERANCE, "mix_distance": MIX_TOLERANCE},
        "entries": entries,
        "summary": summarise(entries),
    }
    return CheckLedger.model_validate(led).model_dump(mode="json")


def read_ledger(path: Path) -> CheckLedger | None:
    if not path.is_file():
        return None
    try:
        return CheckLedger.model_validate_json(path.read_text())
    except ValueError as exc:
        raise CheckError(
            "E_CHECK_LEDGER",
            f"{path} isn't a check ledger: {str(exc).splitlines()[0]}",
            hint="Move it aside or pass another --ledger.",
        ) from exc


def load(predictions: Path, data: Path) -> dict:
    """{sets, later, data_warnings, skipped} for `run_check`."""
    skipped: list[str] = []
    files = prediction_files(predictions)
    sets = read_predictions(files, skipped if predictions.is_dir() else None)
    if not sets:
        raise CheckError(
            "E_CHECK_PREDICTIONS",
            f"No predictions files in {predictions} ({len(skipped)} other JSON file(s)).",
            hint="Pass the folder `caliper report` wrote to, or a file from `caliper forecast --out`.",
        )
    kpis = {p.kpi for p in sets}
    if len(kpis) != 1:
        raise CheckError(
            "E_CHECK_PREDICTIONS",
            f"The predictions are about more than one KPI ({', '.join(sorted(kpis))}).",
            hint="Check each KPI's predictions separately.",
        )
    later, warns = read_later(data, kpis.pop())
    return {"sets": sets, "later": later, "data_warnings": warns, "skipped": skipped}


def run_check(
    predictions: Path,
    data: Path,
    checked_on: str,
    as_run=None,  # noqa: ANN001 - callable(sets, later) -> ({set, forecast}, failures)
) -> dict:
    """Check every predictions set at `predictions` against the dataset at `data`. With
    `as_run`, each covered set also gets its re-forecast under the spend that ran (D695).
    Returns {entries (CheckEntry dicts), data_warnings, sets, skipped (other JSON in the
    folder), as_run_failed}."""
    got = load(predictions, data)
    sets, later = got["sets"], got["later"]
    extra, failed = as_run(sets, later) if as_run is not None else ([], [])
    by = {x["set"]: x["forecast"] for x in extra}
    entries = [e for p in sets for e in check_set(p, later, checked_on, by.get(_set_key(p)))]
    return {
        "entries": entries,
        "data_warnings": got["data_warnings"],
        "sets": len(sets),
        "skipped": got["skipped"],
        "as_run_failed": failed,
    }
