"""In-process helpers for tests: a TestClient over every simulator."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi.testclient import TestClient

from caliper_sim.env import SimEnv
from caliper_sim.serve import MOUNTS, build_app


@dataclass
class SimClient:
    env: SimEnv
    http: TestClient

    def token(self, platform: str, scopes: set[str] | None = None) -> str:
        return self.env.platform(platform).tokens.issue(scopes).access_token

    def url(self, platform: str, path: str) -> str:
        return f"{MOUNTS[platform]}{path}"


def sim_client(env: SimEnv) -> SimClient:
    return SimClient(env, TestClient(build_app(env)))
