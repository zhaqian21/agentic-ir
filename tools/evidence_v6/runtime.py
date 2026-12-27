"""Optional execution-only shortcut for the frozen V6 decision rule.

Use the original Intents for evaluation of raw cosine and protected negatives.
This path supplies only the decision used by Ledger, never diagnostic scores.
"""
from __future__ import annotations

from dataclasses import dataclass

from .intent import Intents, signature


@dataclass(frozen=True)
class Decision:
    kind: str = "other"
    prior: int = 0

    @property
    def repeated(self):
        return self.kind in {"exact", "semantic", "alias"}


class RoutedIntents:
    """Delay vector work until two different surfaces can legally match.

    A different (k, signature) has priority at most 1 in Intents. A repeat
    always has priority 2 or higher. Removing the former cannot alter the
    winning repeat. While a bucket contains just one surface, retain the
    latest instance. Its duplicates have identical features, and recency
    breaks ties. Use the original comparator as soon as a second surface
    appears. Requires a deterministic encoder.
    """
    def __init__(self, encoder):
        self.encoder = encoder
        self.waiting = {}
        self.banks = {}
        self.encoded = set()

    def _encode(self, q):
        self.encoded.add(q)
        return self.encoder(q)

    def predict(self, step, query, k):
        key = k, signature(query)
        if key not in self.banks:
            prior = self.waiting.get(key)
            if prior is None or prior[1] == query:
                self.waiting[key] = step, query
                return Decision("exact", prior[0]) if prior else Decision()
            bank = self.banks[key] = Intents(self._encode if self.encoder else None)
            bank.predict(*self.waiting.pop(key), k)
        result = self.banks[key].predict(step, query, k)
        return Decision(result.kind, result.prior) if result.repeated else Decision()


def route(session):
    """Call immediately after entering episode(), before any prompt or tool."""
    box = session.workspace
    if box.position or type(box.intents) is not Intents or box.intents.history:
        raise ValueError("Requires a fresh V6 session")
    box.intents = RoutedIntents(box.intents.encode)
    return box.intents
