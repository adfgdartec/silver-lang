"""Deterministic trace primitives shared by the Silver runtime."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One deterministic runtime event."""

    index: int
    kind: str
    name: str
    payload: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "kind": self.kind,
            "name": self.name,
            "payload": dict(self.payload),
        }


@dataclass(slots=True)
class TraceLog:
    """Append-only event log with stable hashing."""

    events: list[TraceEvent] = field(default_factory=list)

    def append(self, kind: str, name: str, **payload: object) -> TraceEvent:
        event = TraceEvent(len(self.events), kind, name, dict(payload))
        self.events.append(event)
        return event

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "silver.trace/diamond-1",
            "events": [event.to_dict() for event in self.events],
            "digest": self.digest(),
        }

    def digest(self) -> str:
        encoded = json.dumps(
            [event.to_dict() for event in self.events],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def by_kind(self, kind: str) -> tuple[TraceEvent, ...]:
        return tuple(event for event in self.events if event.kind == kind)

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for event in self.events:
            result[event.kind] = result.get(event.kind, 0) + 1
        return result
