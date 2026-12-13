"""Scheduled Caliper refresh runner with optional Slack webhook summary.

Usage:
  uv run python examples/scheduled-refresh/refresh.py <data_folder> [--mode nightly|weekly]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path


def _run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\nstderr: {proc.stderr}"
        ) from exc


def _post_slack(webhook_url: str, text: str) -> None:
    payload = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        resp.read()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run scheduled Caliper checks and alert Slack.")
    parser.add_argument("folder", type=Path, help="Path to data-contract folder (CSV or Parquet).")
    parser.add_argument(
        "--mode",
        choices=("nightly", "weekly"),
        default="nightly",
        help="nightly: validate + anomalies (<5s). weekly: also runs `caliper iterate`.",
    )
    args = parser.parse_args()

    lines = [f"*Caliper {args.mode} refresh* (`{args.folder}`)"]

    # 1. Data validation
    val = _run_json(["uv", "run", "caliper", "data", "validate", str(args.folder), "--json"])
    if not val.get("ok"):
        errs = "; ".join(e.get("message", "") for e in val.get("errors", []))
        lines.append(f"- Data validation *FAILED*: {errs}")
        msg = "\n".join(lines)
        print(msg)
        if webhook := os.environ.get("SLACK_WEBHOOK_URL"):
            _post_slack(webhook, msg)
        return 1

    warns = val.get("warnings") or []
    lines.append(f"- Data validation: *PASS* ({len(warns)} warning(s))")

    # 2. Residual KPI anomalies (<1s)
    anom = _run_json(["uv", "run", "caliper", "anomalies", str(args.folder), "--top", "5", "--json"])
    top_anoms = (anom.get("data") or {}).get("anomalies") or []
    if top_anoms:
        a0 = top_anoms[0]
        lines.append(
            f"- Top anomaly: `{a0['date']}` ({a0['scope']} {a0['geo']}) "
            f"{a0['pct_surprise']:+.1%} (z={a0['z_score']:+.2f}); {len(top_anoms)} flagged"
        )
    else:
        lines.append("- Anomalies: none above z=3.0")

    # 3. Weekly autonomous model-improvement check
    if args.mode == "weekly":
        it = _run_json(["uv", "run", "caliper", "iterate", str(args.folder), "--json"])
        it_data = it.get("data") or {}
        lines.append(
            f"- Model iteration: promoted=`{it_data.get('promoted')}` "
            f"({it_data.get('winning_candidate')}, ELPD gain {it_data.get('elpd_gain', 0):+.1f})"
        )
        for req in (it_data.get("data_requests") or [])[:3]:
            lines.append(f"  - [{req['priority']}] {req['prompt_for_user']}")

    msg = "\n".join(lines)
    print(msg)
    if webhook := os.environ.get("SLACK_WEBHOOK_URL"):
        _post_slack(webhook, msg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
