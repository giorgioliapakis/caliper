"""Emit envelopes: JSON for agents, short text for people.

`emit` exits the process, so never call it inside `session_scope()`: the exit
would roll the transaction back.
"""

from __future__ import annotations

import json
import sys

import typer

from caliper.contracts import Envelope


def emit(env: Envelope, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(env.model_dump_json(indent=2) + "\n")
    else:
        if env.ok and env.data is not None:
            sys.stdout.write(json.dumps(env.data, indent=2, default=str) + "\n")
        for w in env.warnings:
            sys.stderr.write(f"warning [{w.code}]: {w.message}\n")
        for e in env.errors:
            sys.stderr.write(f"error [{e.code}]: {e.message}\n")
            if e.hint:
                sys.stderr.write(f"  hint: {e.hint}\n")
        for step in env.next_steps:
            sys.stderr.write(f"next: {step}\n")
    raise typer.Exit(int(env.exit_code))
