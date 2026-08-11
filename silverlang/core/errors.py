"""Structured Silver errors."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SilverError(Exception):
    code: str
    message: str
    line: int = 0
    column: int = 0

    def __str__(self) -> str:
        location = f"{self.line}:{self.column}" if self.line else "unknown"
        return f"{self.code} at {location}: {self.message}"
