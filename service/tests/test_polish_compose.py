"""docker-compose.yml takes its project name and Postgres host port from the environment,
so a second isolated stack can run beside the first, and the defaults are unchanged
(project `caliper`, port 5433)."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"
DEFAULT = re.compile(r"^\$\{(?P<var>[A-Z_]+):-(?P<default>[^}]*)\}$")


def _default(value: str, var: str) -> str:
    m = DEFAULT.match(value)
    assert m, f"{value!r} isn't ${{{var}:-default}}"
    assert m["var"] == var
    return m["default"]


def test_compose_reads_project_and_port_from_env_with_unchanged_defaults():
    spec = yaml.safe_load(COMPOSE.read_text())
    assert _default(spec["name"], "CALIPER_COMPOSE_PROJECT") == "caliper"
    (port,) = spec["services"]["postgres"]["ports"]
    bind, rest = port.split(":", 1)
    # Docker bypasses the host firewall, so the database only listens on loopback.
    assert bind == "127.0.0.1"
    host, container = rest.rsplit(":", 1)
    assert _default(host, "CALIPER_PG_PORT") == "5433"
    assert container == "5432"
    # The data volume is named per project, so a second stack doesn't share it.
    assert spec["volumes"] == {"pgdata": None}


def _config(env: dict[str, str]) -> dict:
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CALIPER_COMPOSE")
        and k not in ("CALIPER_PG_PORT", "COMPOSE_PROJECT_NAME")
    }
    out = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "--format", "json"],
        env={**base, **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if out.returncode != 0:
        pytest.skip(f"docker compose config failed: {out.stderr.strip()[:200]}")
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker isn't installed")
def test_docker_compose_resolves_defaults_and_overrides():
    default = _config({})
    assert default["name"] == "caliper"
    assert default["services"]["postgres"]["ports"][0]["published"] == "5433"
    assert default["services"]["postgres"]["ports"][0]["host_ip"] == "127.0.0.1"
    assert default["volumes"]["pgdata"]["name"] == "caliper_pgdata"

    second = _config({"CALIPER_COMPOSE_PROJECT": "caliper2", "CALIPER_PG_PORT": "5434"})
    assert second["name"] == "caliper2"
    assert second["services"]["postgres"]["ports"][0]["published"] == "5434"
    assert second["volumes"]["pgdata"]["name"] == "caliper2_pgdata"
