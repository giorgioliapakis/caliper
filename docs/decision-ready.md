# Decision-ready, and the trust grade

Two separate fields sit on every claim Caliper makes (an `Answer`, a row in the
app's channel table, a `caliper runs show` metric). They answer different
questions, and neither stands in for the other.

## Decision-ready (D191)

A claim is **decision-ready** when both hold:

1. **The fit converged.** `diagnostics.converged` is true: R-hat below 1.01,
   bulk and tail effective sample size at least 400, no divergences, and every
   parameter could be checked. An unconverged fit's interval isn't a real
   interval yet, however narrow it looks.
2. **The interval is narrow enough to act on.** The whole 90% interval sits on
   one side of the line the decision turns on, so the decision doesn't hinge on
   where in the interval the truth is:
   - ROI and marginal ROI: break-even, **1.0** (a dollar in returns more, or
     less, than a dollar);
   - contribution, or a change in the KPI: **zero**.

   The interval must be at least 90%. A narrower one (an 80% interval, say) clears
   the line more easily, so it never makes a claim decision-ready, and the reason
   names its real level.

That's the whole rule. It lives in one place, `service/src/caliper/claims.py`,
and the API, MCP server, CLI and app all read it from there. Each claim also
carries `decision_ready_reason`, one plain sentence saying which part held or
failed, e.g. "Not decision-ready: the 90% interval (0.8 to 1.6) spans
break-even (1.0), so the data can't yet say which side the truth is on."

Budget proposals have their own, stricter gate (D190): every fit they cite
must have converged and be the current model. A proposal can cite a fit whose
claims aren't all decision-ready; the person approving sees which are.

## The trust grade (coming in M4)

`trust_grade` (A to D) says how far a claim has held up when Caliper tried to
break it. Until the trust report ships in M4 it is always empty, shown as
"Not graded yet", and decision-ready never depends on it.

The trust report will grade each claim from evidence Caliper can compute
without an LLM:

- **Spec ensemble:** refit under reasonable alternative specs (adstock
  length, knots, priors, controls). A claim that keeps its sign and rough size
  across them grades higher than one that flips.
- **Synthetic worlds:** the same model recovering known effects in simulated
  worlds shaped like the brand's data (`caliper-sim`). Where it can't recover a
  channel's true ROI in a world like this one, that channel's claim can't grade
  well here either.
- **Rolling refits and holdout:** fits on earlier windows predicting later
  weeks, and how far estimates move as data arrives.
- **Experiments:** agreement with past lift tests and geo holdouts, the
  strongest evidence when it exists.

Each grade will link to the checks behind it, like every other number in
Caliper. Until then, read decision-ready plus the caveats on each claim, and
treat any unexperimented channel as not yet tested.
