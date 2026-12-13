"""Guard errors: a code, a message and a hint, like every Caliper error."""

from __future__ import annotations


class GuardError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.hint = code, message, hint
