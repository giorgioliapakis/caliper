# Scheduled Refresh and Slack Alerts

This template runs Caliper on a schedule (nightly for active geo-test monitoring and anomaly detection, or weekly for full model refreshes) and posts a short summary to Slack.

## How it works

1. Your warehouse job (Snowflake, BigQuery, Hex, dbt, or Airflow) exports the 4 to 6 CSV or Parquet files into a local folder.
2. `refresh.py` runs `caliper data validate`, `caliper anomalies`, and optionally `caliper iterate` (or `caliper guard monitor` during an active geo test).
3. If `SLACK_WEBHOOK_URL` is set, it posts a plain-text summary of any data issues, KPI anomalies, promoted model improvements, and prioritized `data_requests` for the team.

## Run locally

```bash
uv run python examples/scheduled-refresh/refresh.py data/brand --mode weekly
```

With Slack notifications:

```bash
SLACK_WEBHOOK_URL="https://hooks.slack.com/services/..." \
  uv run python examples/scheduled-refresh/refresh.py data/brand --mode nightly
```

Copy `caliper-nightly.yml` into `.github/workflows/` to run on GitHub Actions.
