---
name: analyse-test
description: End a geo test, read it out with every geo method and its interval, explain the result, and use it to calibrate the model. Use when a test has reached its last day, or its readout is due.
---

# Analyse a geo test

1. When the test reaches its last day, end it. This returns the **reversal** change list (undo exactly what the launch list added, from the next day) and the day the readout is due, after the post-period:
   ```bash
   uv run caliper experiments end <experiment_id> -w <workspace> --json
   ```
   Apply the reversal in each platform. Stopping a test early is a `stop_test` proposal a person approves, never this command.

2. After the post-period, load data that covers it (`caliper data load`), then read out:
   ```bash
   uv run caliper readout <experiment_id> -w <workspace> --json
   ```
   Every geo method runs on the design's regions: ratio, TBR, classic TBR and trimmed match. `primary_method` is the first of those with an interval (the order the lab chose on simulated brands); `methods` shows the others. `conclusion` is the plain-English answer with its interval and whether the methods agree. `--dry-run` shows it without recording.

3. Report it honestly: the effect **with its interval**, the method, whether the interval covers zero (then the test didn't show an effect either way), and the methods' agreement. `roi` is revenue per unit of spend (the KPI's lift per unit of spend, times its value). Don't round a wide interval into a firm answer.

4. Calibrate the model with it (Caliper engine, local). First choose which dates the test's return is about, and say which you chose:
   - `--calibrate-scope window`: the test's ROI is taken as the channel's ROI over the whole fitted history. Use it when the channel ran much the same way through the history as during the test (similar creative, targeting and spend level). A test run after the history counts. This is the reading Caliper validated (D639: on 200 simulated brands the tested channel's 90% interval held the truth 93% of the time and was about 2.5x narrower than without the test), so the tested channel's ROI can get that narrower interval, when the channel keeps the default ROI prior and the fit converges inside the calibration table's range (otherwise `W_CALIBRATION_NOT_VALIDATED` or the widest interval; marginal ROI always keeps the widest). Only geo tests (`geo_holdout`, `go_dark`) are taken as the window's ROI; a platform lift study or a scale test is skipped (`W_EXPERIMENT_KIND_NOT_WINDOW`): calibrate with those on the default scope.
   - `--calibrate-scope test` (the default): the ROI is about the test's own days only, as Meridian calibrates. Use it when the channel changed a lot over the history. A test after the history is skipped, and every channel's interval keeps the widest widening (`W_CALIBRATION_TEST_SCOPE`): no study measured this case.
   ```bash
   uv run caliper fit --spec spec.json --calibrate --calibrate-scope window --readout <readout_run_id> -w <workspace> --json
   ```
   `data.calibration` says which test shaped which channel's ROI prior, which weren't used and why, and its `scope`. A readout without a two-sided ROI interval can't calibrate (`W_READOUT_NO_INTERVAL`). With `window`, two tests on one channel would both claim the window's ROI, so only the most precise is used (`W_EXPERIMENT_SAME_WINDOW`). The experiment's status becomes `calibrated`, and the readout is kept as the channel's calibration. When you report the calibrated fit, name the scope and its assumption ("this assumes Meta returned what the test measured across the whole history").
