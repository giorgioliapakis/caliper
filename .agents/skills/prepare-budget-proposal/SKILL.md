---
name: prepare-budget-proposal
description: Turn a fitted model into a budget change proposal a person can approve. Covers the budget ledger (`caliper budgets set`), the safety caps, a dry run, the evidence to cite and how to submit. Use after first-fit, when someone asks to move budget between channels.
---

# Prepare a budget proposal

Agents never change budgets. You write a **proposal**; a person with the approver role approves or rejects it in the app (Approvals page) or the CLI, and applying it is a separate, logged step that a person takes. Every proposal is checked against the workspace's **caps**, hard limits an admin sets that you can't change.

The proposal is a `ProposalIn` ([JSON Schema](../../../contracts/schemas/proposal_in.schema.json), source `caliper.contracts.proposal.ProposalIn`).

1. Set who you are and which workspace you're in (an agent token for this workspace). Commands that act, like `proposals create`, need the token; reads that go straight to the database on this machine (`budgets list`, `proposals list`, `audit list`, `runs show`) don't, because whoever can reach the database is already the operator (D171). Over the API or MCP, every call needs the token.
   ```bash
   export CALIPER_TOKEN=<token>
   export CALIPER_WORKSPACE=<workspace-id>
   ```

2. Start from evidence. Read the latest fit's estimates, with intervals:
   ```bash
   uv run caliper runs show <fit_run_id> --estimates --json
   ```
   Only propose from a fit with `converged: true`: a budget change citing an unconverged fit is refused with `E_EVIDENCE_NOT_CONVERGED`, whose hint names the failing diagnostics (refit with more draws; see first-fit step 4). Each claim's `decision_ready` says whether it is solid enough to act on (the fit converged and the whole 90% interval is on one side of break-even, [docs/decision-ready.md](../../../docs/decision-ready.md)); `trust_grade` is separate and not graded yet. Use `mroi` (the return on the next dollar) to decide where money should move: a channel's average `roi` can be high while its next dollar returns little. If two channels' intervals overlap a lot, the data can't rank them; say so instead of proposing.

   Then re-plan on the Caliper fit (the one first-fit makes) with the **confident gate at 0.8** (D624), the re-plan Caliper ships: `uv run caliper recommend-test <caliper_fit_run_id> --gate 0.8 --json`. It moves money only on channels the data has informed, to the plan whose bad case (the 20% quantile of its gain over today's plan) is best, so a change with a plausible loss is made smaller or not at all. Since D679 it also carries the loss guard by default: it never moves a channel against the direction the plan best on average moves it, and if the plan could lose more than 5% of planned spend in the worst 1 in 10 of the model's scenarios it is scaled back or not made (`data.gated.guard.action`: `none`, `shrunk`, `held`). Say so when it acted. The guard only reads the model's own uncertainty: on simulated brands the large losses came from channels the model misread with confidence, which no guard on the model's ranges can see (D678), so a proposal is still a bet on the model. Propose from `data.gated` (its changes, bad-case and mean gain, the channels it held as not informed, and its sentence), not from the ungated plan beside it. Always pass `--gate 0.8`: without it no gated plan is returned. The call always warns `W_VOI_ADVICE_ONLY`: that is about its ranking of tests, not about `data.gated`, so do not attach it to the budget plan.

3. Read the caps:
   ```bash
   uv run caliper workspace caps -w <workspace-id> --json
   ```
   - `max_daily_change_pct_per_channel`: the most one channel's daily budget may change in one step (10% by default).
   - `max_weekly_change_pct_total`: the most budget, summed over every channel, that may move within 7 days (15% by default).
   - `protected_channels`: channels whose budget can't change at all.
   - `auto_approve`: off unless the brand opted in; even then only within caps and with a Caliper analysis behind it.

   They are read-only to you. If a cap blocks something worth doing, tell a person; don't look for a way around it.

4. Caps are checked against the **budget ledger**, the budgets Caliper has on record, never against the numbers in the proposal. A channel with nothing on record is refused with `H_NO_BASELINE`. A workspace admin records the current daily budgets (this needs an admin's token, not yours; ask a person):
   ```bash
   uv run caliper budgets set meta 1000 --effective-from 2026-01-01 -w <workspace-id> --token <admin_token> --json
   uv run caliper budgets set google_search 800 --effective-from 2026-01-01 -w <workspace-id> --token <admin_token> --json
   ```
   Then read what's on record for the day before your change takes effect (here, a change effective 2026-12-01). `data.channels[].daily` is each channel's budget as the caps see it, including approved changes not yet applied; `data.upcoming` lists changes already scheduled after that day. Over the API it's `GET /api/workspaces/<workspace-id>/budgets?on=2026-11-30`.
   ```bash
   uv run caliper budgets list -w <workspace-id> --on 2026-11-30 --json
   ```

5. Write `proposal.json`. For a budget change:
   - `payload.type`: `budget_change`; `effective_from`: the first day the new budgets apply (a future date).
   - `payload.changes`: per channel, `current_daily` exactly as `caliper budgets list --on <day before effective_from>` shows it (else `E_STALE_BASELINE`) and `proposed_daily`. Stay within the per-channel cap; split bigger moves into steps on different days.
   - `evidence_run_ids`: the fit (and any analysis) runs the proposal rests on. Every fit cited must have converged (`diagnostics.converged: true`) and be the workspace's current model (the latest fit, or one with the identical result); otherwise the proposal is refused. The approver sees each run and whether it converged.
   - `reason`: plain English for the approver: what moves, why, the estimates **with their intervals**, and what would make you wrong.
   - `expected_impact` (optional): the change in the KPI over `horizon_days`, with its interval and the chance it helps. It is shown to the approver but never trusted for auto-approval.

   For example:
   ```json
   {
     "payload": {
       "type": "budget_change",
       "effective_from": "2026-12-01",
       "changes": [
         {"channel": "meta", "current_daily": 1000, "proposed_daily": 1080},
         {"channel": "google_search", "current_daily": 800, "proposed_daily": 760}
       ]
     },
     "evidence_run_ids": ["<fit_run_id>"],
     "reason": "Meta's next dollar returns 1.9 (90% interval 1.4 to 2.4) against Google Search's 0.8 (0.5 to 1.2) in run <fit_run_id>. Moving $80 a day to Meta and $40 a day out of Google Search stays within the 10% daily cap. If Meta's interval widens past 1.0 on the next refresh, reverse it."
   }
   ```

6. Dry-run it. This checks the schema and every cap and changes nothing:
   ```bash
   uv run caliper proposals create proposal.json -w <workspace-id> --dry-run --json
   ```
   `data.within_caps: true` means it would be accepted; `data.evidence` shows each cited run and whether it converged. Otherwise each error has a code and a hint:
   - `E_BAD_PROPOSAL`: the file doesn't match the schema; each error names the field (e.g. `payload.changes[0].proposed_daily`).
   - `H_NO_BASELINE`: no budget on record for a channel; ask an admin (step 4).
   - `E_STALE_BASELINE`: `current_daily` isn't what the ledger says; rebuild from current budgets.
   - `E_CAP_CHANNEL_CHANGE`, `E_CAP_TOTAL_CHANGE`: too big a step; split it or stage it over more weeks.
   - `E_CAP_PROTECTED_CHANNEL`: leave that channel out.
   - `E_CONFLICTING_CHANGE`: that channel already has a change taking effect that day.
   - `E_NO_FIT_EVIDENCE`: a budget change must cite at least one fit.
   - `E_EVIDENCE_NOT_CONVERGED`: a cited fit didn't converge; the hint names the failing diagnostics. Refit; don't cite it.
   - `E_EVIDENCE_SUPERSEDED`: a cited fit isn't the current model any more. Rebuild from the latest fit.

7. Submit it. Submitting the same proposal twice returns the first one, so retrying is safe:
   ```bash
   uv run caliper proposals create proposal.json -w <workspace-id> --json
   uv run caliper proposals list -w <workspace-id> --status pending --json
   ```
   Tell the person it's waiting on the Approvals page, with its id. `decided_by` shows who approved or rejected it once decided.

8. A newer model fit expires pending proposals (they were built on the old numbers). A refit with an identical result (`same_result_as`) doesn't. If yours expired, rebuild it from the new fit.

For a geo test instead of a budget change (`launch_test`), the proposal must cite a design run of exactly that test, and the holdout revenue cap (`max_holdout_revenue_pct`) applies.
