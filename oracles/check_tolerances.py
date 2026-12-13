"""CI guard: a loosened oracle tolerance must be justified in DECISIONS.md.

Compares oracles/tolerances.toml with the version on the base branch. For any
oracle whose atol or rtol grew (or that was removed), DECISIONS.md must have
gain a new line (in the diff against the base) naming the oracle.

Usage: python oracles/check_tolerances.py <base_sha>
CI passes the PR base SHA, or the previous SHA for pushes. A missing base fails
unless it's the repository's first commit.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _git_show(ref: str, path: str) -> str | None:
    try:
        return subprocess.run(
            ["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
    except subprocess.CalledProcessError:
        return None


def loosened(base: dict, head: dict) -> list[str]:
    out = []
    for name, old in base.items():
        new = head.get(name)
        if new is None:
            out.append(name)
            continue
        if float(new["atol"]) > float(old["atol"]) or float(new["rtol"]) > float(old["rtol"]):
            out.append(name)
    return out


def main(base_ref: str = "origin/master") -> int:
    if set(base_ref) == {"0"}:  # GitHub's "before" SHA for a new branch
        print("new branch: no base to compare")
        return 0
    if (
        subprocess.run(["git", "cat-file", "-e", f"{base_ref}^{{commit}}"], cwd=ROOT).returncode
        != 0
    ):
        print(f"base {base_ref} not found; fetch it (fetch-depth: 0)")
        return 1
    base_text = _git_show(base_ref, "oracles/tolerances.toml")
    if base_text is None:
        print("base has no tolerances file; nothing to check")
        return 0
    base = tomllib.loads(base_text)
    head = tomllib.loads((ROOT / "oracles/tolerances.toml").read_text())
    bad = loosened(base, head)
    if not bad:
        print("tolerances: none loosened")
        return 0
    old_dec = _git_show(base_ref, "DECISIONS.md") or ""
    new_dec = (ROOT / "DECISIONS.md").read_text() if (ROOT / "DECISIONS.md").exists() else ""
    added = new_dec[len(old_dec) :] if new_dec.startswith(old_dec) else new_dec
    missing = [n for n in bad if n not in added]
    if missing:
        print(f"Loosened or removed tolerances without a DECISIONS.md entry: {missing}")
        return 1
    print(f"tolerances loosened with justification: {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
