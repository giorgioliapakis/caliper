"""Plain-English sentences for test recommendations (D357).

Every number comes from the ranking; this module only phrases it. Money is rounded to
two significant figures, chances to the nearest 5%, so the sentences don't claim more
precision than the Monte Carlo error allows.
"""

from __future__ import annotations

import math


def money(x: float, currency: str | None = None) -> str:
    sign = "-" if x < 0 else ""
    v = abs(float(x))
    unit = f"{currency} " if currency and currency != "$" else "$"
    if v >= 1e6:
        s = f"{_sig(v / 1e6)}m"
    elif v >= 1e3:
        s = f"{_sig(v / 1e3)}k"
    else:
        s = f"{_sig(v)}"
    return f"{sign}{unit}{s}"


def _sig(v: float) -> str:
    if v == 0:
        return "0"
    d = max(0, 1 - int(math.floor(math.log10(v))))
    r = round(v, d)
    return f"{r:.{d}f}".rstrip("0").rstrip(".") if d else f"{r:.0f}"


def chance(p: float) -> str:
    q = 5 * round(100 * p / 5)
    if p > 0 and q == 0:
        return "under 5%"
    if p < 1 and q == 100:
        return "over 95%"
    return f"{q}%"


def _share(x: float) -> str:
    return f"{round(100 * x)}%"


def describe(c: dict) -> str:
    ch = " + ".join(c["channels"]) if len(c["channels"]) > 1 else c["channels"][0]
    w, share = c["weeks"], _share(c["share"])
    if c["design"] == "go_dark":
        return f"Pausing {ch} for {w} weeks in {share} of regions"
    if c["design"] == "heavy_up":
        m = c["multiplier"]
        how = "Doubling" if abs(m - 2) < 1e-9 else f"Raising to {m:g}x"
        return f"{how} {ch} for {w} weeks in {share} of regions"
    b = c["block_weeks"]
    return f"Alternating {ch} on and off every {b} weeks between two halves of its regions for {w} weeks"


def decision_change(row: dict, today: dict, currency: str | None = None) -> str:
    """The change the test could make, from the mean shift in spend when the plan
    changes."""
    if row["p_change"] <= 0:
        return "No likely result would change the plan."
    shift = row["shift"]
    ups = sorted(((v, c) for c, v in shift.items() if v > 0), reverse=True)
    downs = sorted((v, c) for c, v in shift.items() if v < 0)
    parts = []
    if ups:
        parts.append("more into " + ", ".join(c for _, c in ups[:2]))
    if downs:
        parts.append("less into " + ", ".join(c for _, c in downs[:2]))
    if not parts:
        return "It would rearrange the plan without a clear direction."
    return "When it changes the plan, it mostly moves money " + " and ".join(parts) + "."


def candidate_sentence(row: dict, currency: str | None = None) -> str:
    c = row["candidate"]
    head = describe(c)
    p = chance(row["p_change"])
    evsi = max(row["evsi"], 0.0)
    cost = row["cost"]
    cost_txt = (
        f"costs about {money(cost, currency)}"
        if cost >= 0
        else f"costs nothing (the model expects it to earn about {money(-cost, currency)} "
        "while it runs, a sign the plan should move that way anyway)"
    )
    net = row["net_value"]
    verdict = (
        f"worth about {money(net, currency)} more than not testing"
        if net > 0
        else "not worth its cost"
    )
    return (
        f"{head} has a {p} chance of changing your plan, worth about {money(evsi, currency)}; "
        f"it {cost_txt}, so it is {verdict}."
    )


#: What the ranking is and isn't (D643, after D636/D639/D641/D642): on simulated brands it
#: has never picked a better channel to test than chance, so it is advice, not a claim.
ADVICE_NOTE = (
    "Advice only: this ranking is the model's own estimate of what each test is worth. On "
    "simulated brands it has not picked a better channel to test than choosing at random "
    "(four checks, the last on 240 fresh simulated brands, D642), so treat it as a starting point and "
    "weigh it against what you need to know; any clean test does tend to sharpen the tested "
    "channel's estimate (D639)."
)


def headline(rows: list[dict], today: dict, planned: float, currency: str | None = None) -> str:
    evpi = today["evpi"]
    if not rows:
        return "No candidate test could be planned on this data (see skipped)."
    best = rows[0]
    if best["worth_it"]:
        return (
            f"Highest estimated value (advice, not a proven pick): {best['sentence']} Knowing the truth outright would be worth "
            f"about {money(evpi, currency)} to this plan."
        )
    if evpi < 0.001 * planned:
        why = (
            f"whatever the truth is, the plan barely changes (perfect information would be "
            f"worth about {money(evpi, currency)})"
        )
    else:
        why = (
            f"the best, {describe(best['candidate']).lower()}, is worth about "
            f"{money(max(best['evsi'], 0.0), currency)} to the plan but costs about "
            f"{money(max(best['cost'], 0.0), currency)}"
        )
    return f"By the model's estimate, no test is worth its cost now: {why}."
