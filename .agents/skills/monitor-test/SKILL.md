---
name: monitor-test
description: Watch a running geo test every day for leaks into the holdout regions, campaigns without the exclusions, mid-test edits and delivery drops, and turn each problem into a fix proposal. Use daily while a test runs.
---

# Monitor a running geo test

1. Each morning: `uv run caliper guard monitor <experiment_id> -w <workspace> --token <agent token> --json`. It reads every day the platform has reported since the last run, and the last three again, since platforms fill in late delivery (read-only).

2. Read `data.new_alerts`. Each is one problem, however many days it lasts:
   - `leak`: campaigns that exclude the test regions still deliver there (`value` is the share of usual spend or impressions). Automated types (Advantage+, Performance Max, Smart+) are the usual cause.
   - `campaign_missing_exclusions`: a campaign, often new, lacks the exclusions.
   - `mid_test_edit`: a budget or bid strategy changed during the test.
   - `delivery_drop`: the control regions got far less than usual.
   - `treatment_off_target`: in a scale test, the regions' spend hasn't moved as designed.

3. Each new alert comes with a `test_fix` proposal (`data.proposals`); one seen first by a run without a token gets its proposal on the next run with one. A problem seen after the test's last day proposes no change: end the test and apply the reversal. Tell the person what happened and what the fix does. Once they approve and apply it, apply its change list in the ad account.

4. `caliper experiments show <experiment_id>` shows every day's status and all alerts. When the last day has passed, use the analyse-test skill.

A leak that can't be stopped doesn't end the test: say so, and the readout reads a partial holdout.
