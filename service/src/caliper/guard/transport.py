"""HTTP for the guard's platform clients (D411).

- Only simulator hosts: loopback or the in-process test server. A real ad-platform
  host is refused before any request (E_GUARD_REAL_API).
- Credentials go in headers, never in URLs, and are scrubbed from every error message.
- Rate limits and transient errors are retried with backoff; an expired or revoked
  token is a person's job (H_TOKEN_EXPIRED), not retried.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr

from caliper.guard.errors import GuardError

#: Hosts the guard may call: simulators only (D411).
ALLOWED_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})

#: Makes the HTTP client. Tests swap in the simulators' in-process TestClient.
CLIENT_FACTORY: Callable[[], httpx.Client] = lambda: httpx.Client(timeout=30.0)  # noqa: E731

RETRIES = 5
BACKOFF_S = 0.2


def check_host(base_url: str) -> None:
    host = urlparse(base_url).hostname or ""
    if host not in ALLOWED_HOSTS:
        raise GuardError(
            "E_GUARD_REAL_API",
            f"The guard only reads simulated ad platforms; {host or base_url!r} is not one.",
            hint="Point `[guard.platforms.<name>].base_url` at a simulator "
            "(`caliper-sim serve`, e.g. http://127.0.0.1:8900/meta).",
        )


class Transport:
    def __init__(self, base_url: str, secrets: Iterable[SecretStr] = ()) -> None:
        check_host(base_url)
        self.base_url = base_url.rstrip("/")
        self._secrets = [s.get_secret_value() for s in secrets if s.get_secret_value()]
        self._http = CLIENT_FACTORY()
        self.requests = 0

    def scrub(self, text: str) -> str:
        for s in self._secrets:
            text = text.replace(s, "***")
        return text

    def request(
        self,
        method: str,
        path: str,
        *,
        classify: Callable[[int, Any], str],
        **kw: Any,
    ) -> Any:
        """The decoded JSON body. `classify(status, body)` says ok, retry, auth or fail."""
        url = f"{self.base_url}{path}"
        last: tuple[int, Any] | None = None
        for attempt in range(RETRIES):
            self.requests += 1
            try:
                r = self._http.request(method, url, **kw)
            except httpx.HTTPError as exc:
                last = (0, str(exc))
                time.sleep(BACKOFF_S * 2**attempt)
                continue
            try:
                body = r.json()
            except ValueError:
                body = r.text
            verdict = classify(r.status_code, body)
            if verdict == "ok":
                return body
            last = (r.status_code, body)
            if verdict == "retry":
                time.sleep(BACKOFF_S * 2**attempt)
                continue
            if verdict == "auth":
                raise GuardError(
                    "H_TOKEN_EXPIRED",
                    f"The {path.split('/')[1] or 'platform'} token was refused "
                    f"({r.status_code}): {self.scrub(str(body))[:300]}",
                    hint="A person issues a fresh read-only token and sets it in the "
                    "configured environment variable.",
                )
            break
        status, body = last or (0, "no response")
        raise GuardError(
            "E_GUARD_PLATFORM",
            f"{method} {path} failed ({status}): {self.scrub(str(body))[:300]}",
            hint="Check the connection with `caliper guard check`.",
        )
