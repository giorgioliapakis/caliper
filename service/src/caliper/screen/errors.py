"""The error a screen raises when it can't run on its inputs."""

from __future__ import annotations


class ScreenError(ValueError):
    """A screen can't run on these inputs; `code` is the envelope error code."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint
