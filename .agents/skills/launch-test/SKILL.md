---
name: launch-test
description: Check a designed geo test's setup in the ad account (read-only), get the exact fixes applied, and propose the launch. Use after `caliper design` and before a test's first day.
---

# Launch a geo test

The guard reads the ad account with a read-only token; it never changes it. Fixes are change lists that the company's own agent applies once a person agrees.

1. Check the connection: `uv run caliper guard check -w <workspace> --json`. A token that can write is refused (`H_CREDENTIAL_TOO_BROAD`): ask a person for a read-only one. Never put a token in a file or a message.

2. Audit the setup: `uv run caliper guard audit <experiment_id> -w <workspace> --token <agent token> --json`. Each check is pass, warn or fail:
   - `holdout_exclusions`: no campaign on the channel excludes a control region. Before launch, missing test-region exclusions are pending: the launch's change list adds them from the first day.
   - `location_presence` (Google): campaigns reach people *in* the regions, not people interested in them.
   - `shared_budgets`, `portfolio_bidding`: nothing shared between the test's campaigns and others.
   - `conflicting_experiments`: no platform test on the channel during the test or its post-period.
   - `automated_campaigns`, `account_timezone_currency`, `baseline`: warnings to tell the person about.

3. If it fails, `data.change_list` is exactly what to change, and `data.proposal_id` is the `setup_fix` proposal for it. Stop: a person approves it. Once it's approved and applied, the company's agent makes the changes in the ad account with its own access; then audit again. A launch is refused while the last audit failed.

4. Propose the launch with the design's `launch_proposal` and an agent token, and stop: a person approves it. The company's agent applies each change on its `effective_from` day, not before. On the first day, audit again: the exclusions should now pass.

Say plainly what each warning means for the test.
