"""Charts for `caliper report` (D645): static SVG, a pure function of report.json.

Three charts, each a picture of a table the report already prints (the table stays the
accessible, exact view):

- `roi.svg`: each channel's return per unit spent, its 90% range, and break-even (1)
  where the KPI is money;
- `contribution.svg`: what each channel caused over the data's dates, with its range;
- `budget.svg`: the confident re-plan, today's planned spend against the proposal per
  channel (only when the plan moves money).

Plain SVG text with no plotting library: the same report gives byte-identical files on
every machine, so `caliper replay` can check them. One hue (blue) carries every mark;
identity is the row label, never colour. Hovering a mark shows its numbers (`<title>`).
Dark mode is its own set of steps, chosen by the viewer's colour scheme.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any
from xml.sax.saxutils import escape

# Palette roles (dataviz reference palette: blue ramp, neutral ink, chart surfaces).
_STYLE = """
<style>
  .bg { fill: #fcfcfb; }
  .t1 { fill: #0b0b0b; } .t2 { fill: #52514e; } .t3 { fill: #6f6e69; }
  .grid { stroke: #e4e3df; stroke-width: 1; }
  .ref { stroke: #52514e; stroke-width: 1.5; stroke-dasharray: 4 3; }
  .range { stroke: #86b6ef; stroke-width: 6; stroke-linecap: round; }
  .model { stroke-dasharray: 6 4; stroke-linecap: butt; }
  .link { stroke: #b7d3f6; stroke-width: 2; }
  .dot { fill: #2a78d6; stroke: #fcfcfb; stroke-width: 2; }
  .dot0 { fill: #86b6ef; stroke: #fcfcfb; stroke-width: 2; }
  .dot1 { fill: #1c5cab; stroke: #fcfcfb; stroke-width: 2; }
  text { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  @media (prefers-color-scheme: dark) {
    .bg { fill: #1a1a19; }
    .t1 { fill: #f0efec; } .t2 { fill: #c3c2b7; } .t3 { fill: #a3a29b; }
    .grid { stroke: #383835; }
    .ref { stroke: #c3c2b7; }
    .range { stroke: #256abf; }
    .link { stroke: #184f95; }
    .dot { fill: #3987e5; stroke: #1a1a19; }
    .dot0 { fill: #256abf; stroke: #1a1a19; }
    .dot1 { fill: #86b6ef; stroke: #1a1a19; }
  }
</style>
"""

ROW = 30  # px per channel row
TOP = 58  # title, subtitle and legend
BOTTOM = 34  # axis ticks
WIDTH = 720
CHAR = 7.2  # px per character at 12px, for margins (no font metrics here)


def _ok(x: Any) -> bool:
    # finite and below 1e15: an absurd amount is left off the chart rather than overflow
    return (
        isinstance(x, (int, float))
        and not isinstance(x, bool)
        and math.isfinite(x)
        and abs(x) < 1e15
    )


def _esc(text: str) -> str:
    """XML text: control characters dropped (XML 1.0 forbids them), then escaped."""
    clean = "".join(ch for ch in str(text) if ch in "\t\n" or ord(ch) >= 32)
    return escape(clean, {'"': "&quot;"})


NAME_MAX = 28  # characters of a row label shown; the hover title has the full name


def _label(name: str) -> str:
    return name if len(name) <= NAME_MAX else name[: NAME_MAX - 1] + "…"


def _n(x: float) -> str:
    """A coordinate, fixed to one decimal so output is identical across platforms."""
    s = f"{x:.1f}"
    return "0.0" if s == "-0.0" else s


_UNITS = ((1e9, "bn"), (1e6, "m"), (1e3, "k"))


def short(x: float | None, tick: bool = False) -> str:
    """A compact amount for chart labels (the unit is in the subtitle), three significant
    figures: 28.4m, 7.00m, 950k, 1,200. Axis ticks (`tick`) drop trailing zeros: 10m."""
    if not _ok(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    for div, suf in _UNITS:
        if a >= div * (10 if suf == "k" else 1):
            v = a / div
            d = max(0, 2 - math.floor(math.log10(v)))
            txt = f"{v:.{d}f}"
            if float(txt) >= 1000 and suf != "bn":  # 999.96k rounds to 1.00m
                return short(math.copysign(1000 * div, x), tick)
            if tick and "." in txt:
                txt = txt.rstrip("0").rstrip(".")
            return f"{sign}{txt}{suf}"
    if a >= 9.995 or a == 0:
        return f"{sign}{a:,.0f}"
    txt = f"{a:.{max(0, 2 - math.floor(math.log10(a)))}f}"
    if tick and "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return f"{sign}{txt}"


def short_tick(x: float) -> str:
    return short(x, tick=True)


def ratio_tick(x: float) -> str:
    return f"{x:g}"


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """Round tick values from the last one at or below `lo` to the first at or above `hi`."""
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.floor(lo / step + 1e-9)
    last = math.ceil(hi / step - 1e-9)
    return [round(k * step, 10) for k in range(first, last + 1)]


def _frame(
    title: str,
    subtitle: str,
    rows: int,
    legend: list[tuple[str, str]] | None,
    notes: list[str] | None = None,
) -> list[str]:
    """The chart's frame. `notes` are caveats, one line each under the axis."""
    notes = notes or []
    h = TOP + rows * ROW + BOTTOM + 18 * len(notes)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{h}" '
        f'viewBox="0 0 {WIDTH} {h}" role="img" aria-label="{_esc(title)}">',
        f"<title>{_esc(title)}</title>",
        _STYLE.strip(),
        f'<rect class="bg" x="0" y="0" width="{WIDTH}" height="{h}" rx="6"/>',
        f'<text class="t1" x="16" y="22" font-size="14" font-weight="600">{_esc(title)}</text>',
        f'<text class="t2" x="16" y="40" font-size="12">{_esc(subtitle)}</text>',
    ]
    for k, note in enumerate(notes):
        y = TOP + rows * ROW + BOTTOM + 18 * k + 8
        out.append(f'<text class="t1" x="16" y="{y}" font-size="12">{_esc(note)}</text>')
    if legend:
        x = WIDTH - 16.0
        for cls, label in reversed(legend):
            x -= len(label) * CHAR + 4
            out.append(f'<text class="t2" x="{_n(x)}" y="40" font-size="12">{_esc(label)}</text>')
            x -= 10
            out.append(f'<circle class="{cls}" cx="{_n(x)}" cy="36" r="5"/>')
            x -= 16
    return out


MIN_PLOT = 240  # px: long labels squeeze the plot no further (they may run off instead)


def _plot_span(names: list[str], labels: list[str]) -> tuple[float, float]:
    """(left, right) of the plot area, from the label lengths."""
    left = 24 + CHAR * max([len(n) for n in names] + [4])
    right = WIDTH - 24 - CHAR * max([len(s) for s in labels] + [4])
    return left, max(right, left + MIN_PLOT)


def _axis(out: list[str], x: Callable[[float], float], ticks: list[float], fmt, rows: int) -> None:
    y0, y1 = TOP - 6, TOP + rows * ROW
    for t in ticks:
        out.append(f'<line class="grid" x1="{_n(x(t))}" y1="{y0}" x2="{_n(x(t))}" y2="{y1}"/>')
        out.append(
            f'<text class="t3" x="{_n(x(t))}" y="{y1 + 18}" font-size="11" '
            f'text-anchor="middle">{_esc(fmt(t))}</text>'
        )


def _interval_chart(
    title: str,
    subtitle: str,
    rows: list[tuple[str, Any, Any, Any, str]],
    fmt: Callable[[float | None], str],
    tick: Callable[[float], str],
    ref: float | None = None,
    ref_label: str = "",
    from_zero: bool = False,
    notes: list[str] | None = None,
) -> str:
    """One row per (label, estimate, low, high, kind): a range bar and an estimate dot. The
    bar is solid for a calibrated range, dashed for the model's own (likely too narrow)."""
    vals = [v for _, e, lo, hi, _k in rows for v in (e, lo, hi) if _ok(v)]
    if ref is not None:
        vals.append(ref)
    if from_zero:
        vals.append(0.0)
    lo_v, hi_v = (min(vals), max(vals)) if vals else (0.0, 1.0)
    ticks = nice_ticks(lo_v, hi_v)
    lo_v, hi_v = min(lo_v, ticks[0]), max(hi_v, ticks[-1])
    labels = [
        (
            f"{fmt(e)} ({fmt(lo)} to {fmt(hi)}{', model' if k == 'model' else ''})"
            if _ok(lo) and _ok(hi)
            else fmt(e)
        )
        for _, e, lo, hi, k in rows
    ]
    left, right = _plot_span([_label(r[0]) for r in rows], labels)

    def x(v: float) -> float:
        return left + (v - lo_v) / (hi_v - lo_v or 1.0) * (right - left)

    out = _frame(title, subtitle, len(rows), None, notes)
    _axis(out, x, ticks, tick, len(rows))
    if ref is not None:
        y0, y1 = TOP - 6, TOP + len(rows) * ROW
        out.append(f'<line class="ref" x1="{_n(x(ref))}" y1="{y0}" x2="{_n(x(ref))}" y2="{y1}"/>')
        out.append(
            f'<text class="t2" x="{_n(x(ref) + 4)}" y="{y0 + 2}" font-size="11">'
            f"{_esc(ref_label)}</text>"
        )
    for i, ((name, e, lo, hi, kind), label) in enumerate(zip(rows, labels, strict=True)):
        cy = TOP + i * ROW + ROW / 2
        out.append("<g>")
        out.append(f"<title>{_esc(name)}: {_esc(label)}</title>")
        out.append(
            f'<text class="t1" x="{_n(left - 12)}" y="{_n(cy + 4)}" font-size="12" '
            f'text-anchor="end">{_esc(_label(name))}</text>'
        )
        if _ok(lo) and _ok(hi):
            cls = "range model" if kind == "model" else "range"
            out.append(
                f'<line class="{cls}" x1="{_n(x(lo))}" y1="{_n(cy)}" x2="{_n(x(hi))}" '
                f'y2="{_n(cy)}"/>'
            )
        if _ok(e):
            out.append(f'<circle class="dot" cx="{_n(x(e))}" cy="{_n(cy)}" r="5"/>')
        out.append(
            f'<text class="t2" x="{_n(right + 12)}" y="{_n(cy + 4)}" font-size="12">'
            f"{_esc(label)}</text>"
        )
        # a hit target bigger than the mark, for the hover title
        out.append(
            f'<rect x="0" y="{_n(cy - ROW / 2)}" width="{WIDTH}" height="{ROW}" '
            'fill="transparent"/>'
        )
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _budget_chart(rp: dict[str, Any], cur: str, notes: list[str]) -> str:
    fmt = short
    rows = rp.get("channels") or []
    vals = [
        v
        for c in rows
        for v in (c.get("planned_spend_today"), c.get("planned_spend_new"))
        if _ok(v)
    ]
    lo_v, hi_v = min([0.0, *vals]), max([1.0, *vals])
    ticks = nice_ticks(lo_v, hi_v)
    lo_v, hi_v = min(lo_v, ticks[0]), max(hi_v, ticks[-1])
    labels = [
        f"{fmt(c.get('planned_spend_today'))} to {fmt(c.get('planned_spend_new'))}"
        if (c.get("changed") or c.get("forced"))
        else f"{fmt(c.get('planned_spend_today'))}, no change"
        for c in rows
    ]
    left, right = _plot_span([_label(str(c["channel"])) for c in rows], labels)

    def x(v: float) -> float:
        return left + (v - lo_v) / (hi_v - lo_v or 1.0) * (right - left)

    h = rp.get("horizon_weeks")
    out = _frame(
        "Budget shift: planned spend today and proposed",
        (f"In {cur}; " if cur else "")
        + (f"the confident re-plan over the next {h} weeks" if h else "the confident re-plan")
        + "; Caliper never changes budgets itself",
        len(rows),
        [("dot0", "today"), ("dot1", "proposed")],
        notes,
    )
    _axis(out, x, ticks, short_tick, len(rows))
    for i, (c, label) in enumerate(zip(rows, labels, strict=True)):
        cy = TOP + i * ROW + ROW / 2
        a, b = c.get("planned_spend_today"), c.get("planned_spend_new")
        name = str(c["channel"])
        out.append("<g>")
        out.append(f"<title>{_esc(name)}: {_esc(label)}</title>")
        out.append(
            f'<text class="t1" x="{_n(left - 12)}" y="{_n(cy + 4)}" font-size="12" '
            f'text-anchor="end">{_esc(_label(name))}</text>'
        )
        if _ok(a) and _ok(b):
            out.append(
                f'<line class="link" x1="{_n(x(a))}" y1="{_n(cy)}" x2="{_n(x(b))}" y2="{_n(cy)}"/>'
            )
        if _ok(a):
            out.append(f'<circle class="dot0" cx="{_n(x(a))}" cy="{_n(cy)}" r="5"/>')
        if _ok(b):
            out.append(f'<circle class="dot1" cx="{_n(x(b))}" cy="{_n(cy)}" r="5"/>')
        out.append(
            f'<text class="t2" x="{_n(right + 12)}" y="{_n(cy + 4)}" font-size="12">'
            f"{_esc(label)}</text>"
        )
        out.append(
            f'<rect x="0" y="{_n(cy - ROW / 2)}" width="{WIDTH}" height="{ROW}" '
            'fill="transparent"/>'
        )
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


UNCONVERGED = "The model did not converge: don't act on these numbers."
MODEL_RANGE = "Dashed bars are the model's own range, likely too narrow (no calibration)."


def charts(rep: dict[str, Any], units: dict[str, Any]) -> dict[str, str]:
    """{file name: SVG} for the report. `units` is the Markdown's (`render._units`): `per`
    (the ROI unit), `caused` (the contribution's name), `unvalued` (no break-even), `cur`
    and `cunit` (the contribution's unit: the currency, or the KPI). A chart travels
    without the report, so each carries the report's caveats: an unconverged fit, and
    which ranges are only the model's own."""
    out: dict[str, str] = {}
    warn = [UNCONVERGED] if (rep.get("fit") or {}).get("converged") is False else []
    chans = rep.get("channels") or []

    def notes(rows: list[tuple]) -> list[str]:
        return warn + ([MODEL_RANGE] if any(r[4] == "model" for r in rows) else [])

    if chans:
        roi = [
            (c["channel"], c.get("roi"), c.get("roi_low"), c.get("roi_high"), c.get("roi_interval"))
            for c in chans
        ]
        out["roi.svg"] = _interval_chart(
            "Return per unit spent, by channel",
            f"{units['per']}; dot: estimate, bar: 90% range",
            roi,
            units["ratio"],
            ratio_tick,
            ref=None if units["unvalued"] else 1.0,
            ref_label="break-even",
            notes=notes(roi),
        )
        caused = units["caused"]
        cunit = units.get("cunit")
        con = [
            (
                c["channel"],
                c.get("contribution"),
                c.get("contribution_low"),
                c.get("contribution_high"),
                c.get("contribution_interval"),
            )
            for c in chans
        ]
        out["contribution.svg"] = _interval_chart(
            f"{caused[0].upper() + caused[1:]} by each channel",
            (f"In {cunit}, over" if cunit else "Over")
            + " the data's dates; dot: estimate, bar: 90% range",
            con,
            short,
            short_tick,
            from_zero=True,
            notes=notes(con),
        )
    rp = rep.get("replan")
    if rp and rp.get("moves") and rp.get("channels"):
        out["budget.svg"] = _budget_chart(rp, units.get("cur") or "", warn)
    return out
