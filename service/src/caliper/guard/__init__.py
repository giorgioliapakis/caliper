"""The experiment guard: read-only checks of the ad accounts a geo test runs in (D410-).

Before launch, a setup audit (pass, warn or fail per check, plus the change list that
fixes the failures). During the test, daily monitoring: delivery leaking into holdout
regions, campaigns without the exclusions, edits mid-test, delivery drops. Each new
problem is an alert in the audit log and a `test_fix` proposal a person approves. At
the end, the reversal list, the post-period and the readout date. It also imports
platform lift studies for calibration.

The guard only reads. Its clients refuse a token that can write (least privilege) and
any host but a simulator's: no real ad-platform API is ever called.
"""
