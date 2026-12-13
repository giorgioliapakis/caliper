"""The confidence-gated re-plan (opt-in; D470-D476, D624).

Since D624 `gated_plan` is the **confident re-plan** (below, `confident_plan`); the
channel gate of D470-D476 (`elimination_path`, `channel_gate`) stays for its bench and
for comparison. What follows describes the channel gate.

The re-plan on the posterior mean moves every channel the mean says to move, however
unsure the posterior is. The gated re-plan keeps a channel's change only if the plan
with it beats the best plan without it (that channel held at today's level, the rest
re-planned around it) in at least a share `q` of the posterior draws. It drops the
least sure channel first and re-plans, until every channel still moving clears `q`, or
nothing moves.

On the fresh eval set v4 (180 simulated brands, D473), with the converge model and the
default widening, `q = 0.9` beat leaving the plan alone (-3.04 ± 1.44 % of planned
spend) with no business model worse beyond noise, where the ungated re-plan was +2.80
± 2.90. It is an option, not the default (the owner's call).
"""

from __future__ import annotations

import numpy as np


def per_draw_profit(table, cost, choice: list[int]) -> np.ndarray:
    """(N,) each draw's profit of the plan `choice` (revenue less spend)."""
    t = np.asarray(table, float)
    c = np.asarray(cost, float)
    rows = np.arange(c.shape[0])
    return t[:, rows, list(choice)].sum(axis=1) - c[rows, list(choice)].sum()


def _decide(mean_rev, cost, allowed, status_quo, cap, units) -> list[int]:
    from caliper.voi.model import _engine

    tab = np.ascontiguousarray(np.asarray(mean_rev, float)[None, :, :])
    choice, _, _ = _engine().voi_decide(
        tab,
        np.ascontiguousarray(np.asarray(cost, float)),
        list(map(bool, allowed)),
        list(status_quo),
        float(cap),
        int(units),
    )
    return [int(x) for x in choice]


def elimination_path(table, cost, allowed, status_quo, cap, units) -> list[dict]:
    """The channel gate's steps, the same for every threshold. Start from the re-plan on
    the posterior mean. At each step, for each channel the plan moves that can be held
    at today's level, the chance over the draws that the plan beats the best plan with
    that channel held there (the rest re-planned around it). The least sure channel is
    then held and the rest re-planned, until no holdable channel moves. Each step: its
    plan, those chances (`p`, by channel index), the plans they were compared with
    (`without`) and the moves the cap forces (`forced`).

    A channel can be held only if a plan within the cap still exists with it (and every
    channel already held) at today's level. When the cap is below today's spend, the
    cuts it forces can't be held back: they are kept, and named `forced` (D477). With
    a cap at or above today's spend, every channel is holdable and the path ends at
    today's plan."""
    t = np.asarray(table, float)
    mean_rev = t.mean(axis=0)
    c = np.asarray(cost, float)
    m, k = c.shape
    sq = list(status_quo)

    def mask(held: set[int]) -> list[bool]:
        return [
            bool(allowed[j * k + i]) and (j not in held or i == sq[j])
            for j in range(m)
            for i in range(k)
        ]

    def feasible(held: set[int]) -> bool:
        al = mask(held)
        least = 0.0
        for j in range(m):
            opts = [c[j, i] for i in range(k) if al[j * k + i]]
            if not opts:
                return False
            least += min(opts)
        # the same tolerance as `decision.build`'s check of the whole problem
        return least <= cap * (1 + 1e-9)

    def solve(held: set[int]) -> list[int]:
        return _decide(mean_rev, c, mask(held), sq, cap, units)

    held: set[int] = set()
    path = []
    d = solve(held)
    while True:
        moved = [j for j in range(m) if d[j] != sq[j]]
        holdable = [j for j in moved if feasible(held | {j})]
        u = per_draw_profit(t, c, d)
        p, alts = {}, {}
        for j in holdable:
            alts[j] = solve(held | {j})
            p[j] = float((u - per_draw_profit(t, c, alts[j]) > 0).mean())
        step = {
            "choice": list(d),
            "p": {str(j): v for j, v in p.items()},
            "without": {str(j): a for j, a in alts.items()},
        }
        forced = [j for j in moved if j not in p]
        if forced:
            step["forced"] = [str(j) for j in forced]
        path.append(step)
        if not holdable:
            return path
        held.add(min(holdable, key=lambda j: (p[j], j)))
        d = solve(held)


def channel_gate(path: list[dict], q: float) -> list[int]:
    """The first step of the path at which every holdable moved channel is at least `q`
    sure to pay against holding it at today's level (the last step, where nothing
    holdable moves, always qualifies)."""
    for step in path:
        if all(v >= q for v in step["p"].values()):
            return list(step["choice"])
    raise ValueError("the path doesn't end where nothing holdable moves")


def gated_plan(
    problem, q: float, channels: list[str], guard: tuple[float, float] | None = None
) -> dict:
    """The gated re-plan at confidence `q` on a decision `problem` (`decision.Problem`):
    the confident re-plan (D624, `confident_plan`), with the loss guard if `guard` is set
    (D678)."""
    return confident_plan(problem, q, channels, guard)


def channel_gated_plan(problem, q: float, channels: list[str]) -> dict:
    """D476's channel gate on a decision `problem`: its multipliers and spend, the
    channels held at today's level with how sure the posterior was of each, how sure it
    is of every change it keeps, and the changes the cap forces."""
    pb = problem
    path = elimination_path(pb.table, pb.cost, pb.allowed, pb.status_quo, pb.cap, pb.decision.units)
    choice = channel_gate(path, q)
    step = next(s for s in path if s["choice"] == choice)
    held = {}
    for s in path:
        if s is step:
            break
        j = min(s["p"], key=lambda x: (s["p"][x], int(x)))
        held[channels[int(j)]] = s["p"][j]
    return {
        "threshold": q,
        "multipliers": {c: float(pb.grid[choice[j]]) for j, c in enumerate(channels)},
        "spend": {c: float(pb.cost[j, choice[j]]) for j, c in enumerate(channels)},
        "kept": {channels[int(j)]: v for j, v in step["p"].items()},
        "held": held,
        "forced": [channels[int(j)] for j in step.get("forced", [])],
        "moves": choice != list(pb.status_quo),
    }


# --- the confident re-plan (D624) ---------------------------------------------------------

#: A channel is moved only if the data has narrowed its ROI posterior to at most this
#: share of its prior's spread (log sd). Wider: the model's view of it is still mostly
#: its starting assumption, and a re-plan shouldn't move money on an assumption.
INFORMED_MAX_WIDTH = 0.8
#: Shrinkages of the mean-optimal plan toward today's that seed the search (share of the
#: way, in grid steps, from today's level to the mean-optimal one).
SEED_SHARES = (0.25, 0.5, 0.75, 1.0)


def gain_draws(table, cost, status_quo) -> np.ndarray:
    """(M, K, N): each channel's change in profit, per draw, from moving it from today's
    level to each level of the grid (revenue gained less spend added)."""
    t = np.asarray(table, float)
    c = np.asarray(cost, float)
    rows = np.arange(c.shape[0])
    sq = list(status_quo)
    rev = t - t[:, rows, sq][:, :, None]  # (N, M, K)
    spend = c - c[rows, sq][:, None]  # (M, K)
    return np.ascontiguousarray(np.transpose(rev, (1, 2, 0)) - spend[:, :, None])


def width_known(problem) -> list[bool]:
    """Which channels have a known ROI width (posterior over a known starting prior)."""
    w = getattr(problem, "roi_width", None)
    m = np.asarray(problem.cost).shape[0]
    if w is None:
        return [False] * m
    return [bool(np.isfinite(x)) for x in np.asarray(w, float)]


def informed(problem) -> list[bool]:
    """Which channels the data has informed enough to move (`INFORMED_MAX_WIDTH`). A
    channel whose width isn't known (its starting prior wasn't recorded) is not: the rule
    can't tell whether the data has spoken, so it holds the channel and says why."""
    w = getattr(problem, "roi_width", None)
    m = np.asarray(problem.cost).shape[0]
    if w is None:
        return [False] * m
    return [bool(np.isfinite(x) and x <= INFORMED_MAX_WIDTH) for x in np.asarray(w, float)]


def _score(x, kth) -> tuple[float, float]:
    return float(np.partition(x, kth)[kth]), float(x.mean())


def _better(a, b, tol) -> bool:
    return a[0] > b[0] + tol or (abs(a[0] - b[0]) <= tol and a[1] > b[1] + tol)


def _ascent(d, cost, allowed, cap, start, kth, tol) -> tuple[list[int], tuple[float, float]]:
    """Steepest ascent from `start` on (the plan's gain at the kth smallest draw, its mean
    gain), within the cap. The moves: any one channel to any level; any two channels to
    any two levels (a reallocation between them); and raising one channel to any level,
    funded by cutting the others one grid step at a time, the cut that hurts the plan's
    score least first, until the plan is back within the cap (a reallocation funded
    across several channels)."""
    m, k, _ = d.shape
    rows = np.arange(m)
    cur = list(start)
    g = d[rows, cur].sum(axis=0)
    best = _score(g, kth)
    levels = [np.flatnonzero(allowed[j]) for j in range(m)]
    while True:
        spend = float(cost[rows, cur].sum())
        top, top_s = None, best
        # one channel, or two channels together, to any allowed levels
        for a in range(m):
            for ia in levels[a]:
                if ia == cur[a]:
                    continue
                sa = spend - cost[a, cur[a]] + cost[a, ia]
                ga = g + d[a, ia] - d[a, cur[a]]
                if sa <= cap:
                    s = _score(ga, kth)
                    if _better(s, top_s, tol):
                        top, top_s = ((a, ia),), s
                for b in range(a + 1, m):
                    ib = levels[b][levels[b] != cur[b]]
                    ib = ib[sa - cost[b, cur[b]] + cost[b, ib] <= cap]
                    if ib.size == 0:
                        continue
                    gb = ga[None, :] + d[b, ib] - d[b, cur[b]][None, :]  # (|ib|, N)
                    q = np.partition(gb, kth, axis=1)[:, kth]
                    mu = gb.mean(axis=1)
                    for r in range(ib.size):
                        s = (float(q[r]), float(mu[r]))
                        if _better(s, top_s, tol):
                            top, top_s = ((a, ia), (b, int(ib[r]))), s
        # one channel raised, funded by cuts across the others
        for a in range(m):
            for ia in levels[a]:
                if cost[a, ia] <= cost[a, cur[a]]:
                    continue
                x = list(cur)
                x[a] = int(ia)
                gx = g + d[a, ia] - d[a, cur[a]]
                over = spend - cost[a, cur[a]] + cost[a, ia] - cap
                while over > 0:
                    pick, pick_s = None, None
                    for b in range(m):
                        if b == a:
                            continue
                        lower = levels[b][cost[b, levels[b]] < cost[b, x[b]]]
                        if lower.size == 0:
                            continue
                        ib = int(lower[np.argmax(cost[b, lower])])  # one step down
                        s = _score(gx + d[b, ib] - d[b, x[b]], kth)
                        if pick is None or _better(s, pick_s, 0.0):
                            pick, pick_s = (b, ib), s
                    if pick is None:
                        break
                    b, ib = pick
                    over -= cost[b, x[b]] - cost[b, ib]
                    gx = gx + d[b, ib] - d[b, x[b]]
                    x[b] = ib
                if over > 0:
                    continue
                s = _score(gx, kth)
                if _better(s, top_s, tol):
                    top, top_s = tuple((j, x[j]) for j in range(m) if x[j] != cur[j]), s
        if top is None:
            return cur, best
        for j, i in top:
            g += d[j, i] - d[j, cur[j]]
            cur[j] = int(i)
        best = top_s


def _seeds(pb, cost, allowed, cap, start) -> list[list[int]]:
    """Where the search starts: `start`, and the plan that's best on the posterior mean
    (over the channels allowed to move) with its shrinkages toward `start`."""
    m, k = cost.shape
    out = [list(start)]
    try:
        mean_rev = np.asarray(pb.table, float).mean(axis=0)
        units = int(getattr(getattr(pb, "decision", None), "units", 500))
        best = _decide(mean_rev, cost, allowed.ravel().tolist(), list(start), cap, units)
    except (ValueError, RuntimeError):
        return out
    for t in SEED_SHARES:
        x = [int(round(start[j] + t * (best[j] - start[j]))) for j in range(m)]
        x = [x[j] if allowed[j, x[j]] else best[j] for j in range(m)]
        if cost[np.arange(m), x].sum() <= cap and x not in out:
            out.append(x)
    return out


def _search(pb, d, cost, allowed, cap, start, kth, tol) -> tuple[list[int], tuple[float, float]]:
    """The best local optimum of `_ascent` over the seeds of `_seeds`."""
    found = None
    for seed in _seeds(pb, cost, allowed, cap, start):
        x, s = _ascent(d, cost, allowed, cap, seed, kth, tol)
        if found is None or _better(s, found[1], tol):
            found = (x, s)
    return found


#: The loss guard's defaults (queue item 5c, D678; the product default since D679, through
#: `voi.service.Options.loss_guard`): the percentile of the posterior gain that is the
#: plan's bad case, and the most of planned spend that bad case may lose.
LOSS_GUARD = (10.0, 0.05)
#: How far toward today's plan the guard shrinks a plan, in turn (share of each move, in
#: grid steps, that is kept).
GUARD_SHRINK = (0.75, 0.5, 0.25)


def no_reversal(problem, allowed: np.ndarray) -> np.ndarray:
    """`allowed` (M, K) cut to the side of today's level the plan best on the posterior
    mean (the ungated re-plan) moves each channel: a channel it raises can't be cut, one
    it cuts can't be raised; one it keeps may move either way. Attempt 5's loss (D664):
    the confident plan cut a channel the mean plan raised, to fund another."""
    cost = np.asarray(problem.cost, float)
    m, k = cost.shape
    sq = [int(x) for x in problem.status_quo]
    try:
        ung = _decide(np.asarray(problem.table, float).mean(axis=0), cost,
                      np.asarray(problem.allowed, bool).ravel().tolist(), sq, problem.cap,
                      int(getattr(getattr(problem, "decision", None), "units", 500)))  # fmt: skip
    except (ValueError, RuntimeError) as exc:  # a solver refusal: the caller's envelope error
        raise ValueError(f"the loss guard's mean plan: {exc}") from exc
    out = allowed.copy()
    idx = np.arange(k)
    for j in range(m):
        if ung[j] > sq[j]:
            out[j, idx < sq[j]] = False
        elif ung[j] < sq[j]:
            out[j, idx > sq[j]] = False
    return out


def _shrunk(choice: list[int], sq: list[int], t: float) -> list[int]:
    """Each move cut to the share `t` of its grid steps: raises rounded down, cuts
    rounded up, so a shrunk reallocation keeps enough cuts to pay for its raises."""
    out = []
    for c, s in zip(choice, sq, strict=True):
        n = (c - s) * t
        if n > 0:
            out.append(s + int(np.floor(n + 1e-9)))
        else:
            out.append(s - int(np.ceil(-n - 1e-9)))
    return out


def loss_guard(
    d, cost, allowed, sq, choice, cap, pct: float, share: float, kth: int = 0
) -> tuple[list[int], dict]:
    """The loss guard (D678) on a plan `choice`: if its gain at the `pct` percentile of
    the posterior draws loses more than `share` of planned spend, every move is shrunk
    toward today's plan (`GUARD_SHRINK`) until it doesn't; if none passes, today's plan.
    A shrunk plan must still beat today's plan at the confident re-plan's own bad case
    (its gain at the `kth` smallest draw is positive). Returns the plan and what the guard
    did."""
    m = cost.shape[0]
    rows = np.arange(m)
    floor = -share * float(cost[rows, sq].sum())

    def bad(x) -> float:
        return float(np.percentile(d[rows, x].sum(axis=0), pct))

    info = {"percentile": float(pct), "max_loss_share": float(share), "action": "none",
            "kept_share": 1.0, "bad_case_before": bad(choice)}  # fmt: skip
    if choice == sq or info["bad_case_before"] >= floor:
        return list(choice), info
    for t in GUARD_SHRINK:
        x = _shrunk(choice, sq, t)
        if x == sq:
            break
        if (
            all(allowed[j, x[j]] for j in range(m))
            and cost[rows, x].sum() <= cap
            and bad(x) >= floor
            and np.partition(d[rows, x].sum(axis=0), kth)[kth] > 0
        ):
            return x, {**info, "action": "shrunk", "kept_share": t}
    return list(sq), {**info, "action": "held", "kept_share": 0.0}


def confident_plan(
    problem, q: float, channels: list[str], guard: tuple[float, float] | None = None
) -> dict:
    """The confident re-plan (D624) at confidence `q`.

    1. Only channels the data has informed may move (`informed`): a channel whose ROI
       posterior is still about as wide as its prior stays at today's level.
    2. Among plans within the cap, it picks the one whose bad case is best: the plan's
       profit gain over today's plan at the (1 - q) quantile of the posterior draws (at
       q = 0.8, the outcome it beats in four scenarios of five), the mean gain breaking
       ties. A plan is changed only where that bad case is better than keeping today's
       plan (whose gain is zero in every draw), so a change with a plausible loss is
       made smaller, or not made.

    The search (`_search`) is steepest ascent from several starts (today's plan, the
    plan best on the posterior mean, and points between them) over moves of one channel,
    two channels, and a raise funded by cuts across several. It finds a local optimum,
    not a guaranteed best plan. When the cap is below today's spend it starts from the
    cheapest plan, cutting only informed channels if that is enough and every channel if
    not; those cuts are `forced`. Spend never exceeds the cap.

    A channel whose width isn't known (`width_unknown`: its starting prior wasn't
    recorded) is held like an uninformed one, and named apart.

    `guard` (percentile, share; D678): the loss guard. The search never moves a channel
    against the direction the plan best on the posterior mean moves it (`no_reversal`),
    and a plan whose gain at that percentile loses more than that share of planned spend
    is shrunk toward today's plan, or not made (`loss_guard`). Not applied when the cap
    forces cuts."""
    pb = problem
    cost = np.asarray(pb.cost, float)
    m, k = cost.shape
    sq = [int(x) for x in pb.status_quo]
    inf = informed(pb)
    known = width_known(pb)
    base_allowed = np.asarray(pb.allowed, bool).reshape(m, k)
    allowed = base_allowed.copy()
    for j in range(m):
        if not inf[j]:
            allowed[j] = False
            allowed[j, sq[j]] = True
    d = gain_draws(pb.table, cost, sq)
    n = d.shape[2]
    kth = min(max(int(np.floor((1 - q) * (n - 1))), 0), n - 1)
    cap = float(pb.cap) * (1 + 1e-9)
    tol = 1e-6 * float(cost[np.arange(m), sq].sum())
    start, binds = list(sq), cost[np.arange(m), sq].sum() > cap
    if binds:
        # the cap forces cuts: start from the least spend, cutting informed channels
        # only if that is enough; else a channel the data hasn't informed may be cut
        # too, but never raised
        cut_only = allowed.copy()
        for j in range(m):
            if not inf[j]:
                cut_only[j] = base_allowed[j] & (cost[j] <= cost[j, sq[j]])
        for pool in (allowed, cut_only):
            start = [int(min(np.flatnonzero(pool[j]), key=lambda i: cost[j, i])) for j in range(m)]
            if cost[np.arange(m), start].sum() <= cap:
                allowed = pool
                break
        else:
            raise ValueError("the cap is below the least the plan can spend")
    if guard is not None and not binds:
        allowed = no_reversal(pb, allowed)
    choice, (bad, _mean) = _search(pb, d, cost, allowed, cap, start, kth, tol)
    if not binds and bad <= tol:
        choice = list(sq)  # no change's bad case beats today's plan
    guard_info = None
    if guard is not None:
        if binds:
            guard_info = {"percentile": float(guard[0]), "max_loss_share": float(guard[1]),
                          "action": "not_applied_cap_binds"}  # fmt: skip
        else:
            choice, guard_info = loss_guard(d, cost, allowed, sq, choice, cap, *guard, kth=kth)
    g = d[np.arange(m), choice].sum(axis=0)
    moved = [j for j in range(m) if choice[j] != sq[j]]
    # with a binding cap, the cuts below today's level are what the cap requires
    forced = [j for j in moved if cost[j, choice[j]] < cost[j, sq[j]]] if binds else []
    out = {
        "threshold": q,
        "rule": "confident",
        "multipliers": {c: float(pb.grid[choice[j]]) for j, c in enumerate(channels)},
        "spend": {c: float(cost[j, choice[j]]) for j, c in enumerate(channels)},
        "changed": [channels[j] for j in moved if j not in forced],
        "forced": [channels[j] for j in forced],
        "not_informed": [
            channels[j] for j in range(m) if known[j] and not inf[j] and choice[j] == sq[j]
        ],
        "width_unknown": [channels[j] for j in range(m) if not known[j] and choice[j] == sq[j]],
        "roi_width": None
        if getattr(pb, "roi_width", None) is None
        else {c: float(pb.roi_width[j]) for j, c in enumerate(channels)},
        "gain_bad_case": float(np.partition(g, kth)[kth]) if moved else 0.0,
        "gain_mean": float(g.mean()) if moved else 0.0,
        "chance_gain": float((g > 0).mean()) if moved else 0.0,
        "moves": choice != sq,
    }
    if guard_info is not None:
        out["guard"] = guard_info
    return out


def sentence(g: dict) -> str:
    """Plain English for the gated re-plan."""
    if g.get("rule") != "confident":
        return _channel_sentence(g)
    q = round(100 * g["threshold"])
    out = f"Confident re-plan at {q}%: "
    if not g["moves"] and (g.get("guard") or {}).get("action") == "held":
        out += "keep today's plan."
    elif not g["moves"]:
        out += "keep today's plan. No change pays in the bad case the model finds plausible."
    else:
        moved = g["changed"] + g["forced"]
        out += "change " + ", ".join(f"{c} (x{g['multipliers'][c]:.2f})" for c in moved) + "."
        out += (
            f" In {q}% of the scenarios the model finds plausible it earns at least "
            f"{g['gain_bad_case']:,.0f} more than today's plan ({g['gain_mean']:,.0f} on average)."
        )
        if g["forced"]:
            out += " The spending cap requires changing " + ", ".join(g["forced"]) + "."
    gd = g.get("guard") or {}
    if gd.get("action") in ("shrunk", "held"):
        odds = round(100 / gd["percentile"])
        lim = f"{100 * gd['max_loss_share']:g}% of planned spend"
        if gd["action"] == "shrunk":
            out += (
                f" Scaled back from the model's first choice, toward today's plan (raises "
                f"rounded down, cuts up), so that in the worst 1 in {odds} scenarios it loses no "
                f"more than {lim}."
            )
        else:
            out += (
                f" The model's first choice could lose more than {lim} in the worst 1 in "
                f"{odds} scenarios, even scaled back, so it isn't suggested."
            )
    elif gd.get("action") == "not_applied_cap_binds":
        out += " The loss guard doesn't apply here: the spending cap requires these cuts."
    if g["not_informed"]:
        out += (
            " Held at today's level because the data hasn't told the model much about them "
            "yet: " + ", ".join(g["not_informed"]) + "."
        )
    if g.get("width_unknown"):
        out += (
            " Held at today's level because the model's starting assumption about them "
            "wasn't recorded, so it can't tell how much the data has added: "
            + ", ".join(g["width_unknown"])
            + "."
        )
    return out


def _channel_sentence(g: dict) -> str:
    """Plain English for D476's channel gate."""
    q = round(100 * g["threshold"])
    if not g["moves"]:
        return (
            f"Gated at {q}%: keep today's plan. The model isn't at least {q}% sure that any "
            "change pays."
        )
    kept = ", ".join(f"{c} (x{g['multipliers'][c]:.2f})" for c in g["kept"])
    out = f"Gated at {q}%:" + (f" change {kept}." if kept else "")
    if g.get("forced"):
        out += (
            " The spending cap requires changing "
            + ", ".join(f"{c} (x{g['multipliers'][c]:.2f})" for c in g["forced"])
            + "."
        )
    if g["held"]:
        out += (
            " Hold "
            + ", ".join(f"{c} ({round(100 * p)}% sure)" for c, p in g["held"].items())
            + f" at today's level: under {q}% sure the change pays."
        )
    return out
