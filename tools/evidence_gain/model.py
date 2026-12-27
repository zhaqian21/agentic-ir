"""Small regularized predictors for immediate read value, search value and empty reads."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import exp, isfinite
from functools import lru_cache
import json
from pathlib import Path

from .signals import FEATURES, extract
from .search import SEARCH_FEATURES

VERSION = "paired-gain-v2"
# Values use [0,1]. A new access alone earns 1/2, an additional matched hop earns 1/2.
EMPTY_COST = 0.25
MIN_MARGIN = 0.05
RIDGE = 1.0


def probability(coefficients, features):
    z = coefficients[0] + sum(a * b for a, b in zip(coefficients[1:], features, strict=True))
    return 1 / (1 + exp(-max(-35, min(z, 35))))


@dataclass(frozen=True)
class Decision:
    change: bool
    reason: str
    read: float
    search: float
    empty: float
    gain: float


@dataclass(frozen=True)
class Model:
    read: tuple
    search: tuple
    empty: tuple

    def __post_init__(self):
        for w, fields in ((self.read, FEATURES), (self.search, SEARCH_FEATURES), (self.empty, FEATURES)):
            if len(w) != len(fields) + 1 or not all(isfinite(x) for x in w):
                raise ValueError("Invalid predictor")

    def evaluate(self, reason, features, search_features):
        for vector, fields in ((features, FEATURES), (search_features, SEARCH_FEATURES)):
            if len(vector) != len(fields) or not all(isfinite(x) and abs(x) <= 1 for x in vector):
                raise ValueError("Invalid signals")
        read = probability(self.read, features)
        search = probability(self.search, search_features)
        empty = probability(self.empty, features)
        gain = read - search - EMPTY_COST * empty
        accept = not reason and gain > MIN_MARGIN
        return Decision(accept, reason or ("read" if accept else "insufficient-gain"),
                        read, search, empty, gain)

    def decide(self, candidate):
        return self.evaluate(*extract(candidate), candidate.search_features)

    def export(self):
        return dict(version=VERSION, features=list(FEATURES), search_features=list(SEARCH_FEATURES),
                    empty_cost=EMPTY_COST,
                    margin=MIN_MARGIN, ridge=RIDGE, coefficients=asdict(self))

    @classmethod
    def load(cls, path=None):
        if path is None:
            return development_model()
        data = json.loads(Path(path).read_bytes())
        if (data["version"], data["features"], data["search_features"], data["empty_cost"],
                data["margin"], data["ridge"]) != (
                VERSION, list(FEATURES), list(SEARCH_FEATURES), EMPTY_COST, MIN_MARGIN, RIDGE):
            raise ValueError("Model and feature schema disagree")
        return cls(**{k: tuple(v) for k, v in data["coefficients"].items()})


@lru_cache(maxsize=1)
def development_model():
    """Fit the public numeric summaries once. Serialized coefficients stay local."""
    from .evaluate import load_inputs

    return fit(*load_inputs())


def target(row, kind):
    return (row["useful_" + kind] + row[kind + "_clue"]) / 2


def _weights(rows):
    """One unit per question. Split evenly across arms, then first vs later nominations."""
    from collections import Counter, defaultdict

    arms, positions, counts = defaultdict(set), defaultdict(set), Counter()
    for r in rows:
        group = r["num"], r["arm"]
        arms[r["num"]].add(r["arm"])
        positions[group].add(r["first"])
        counts[group, r["first"]] += 1
    for r in rows:
        group = r["num"], r["arm"]
        yield 1 / (len(arms[r["num"]]) * len(positions[group]) * counts[group, r["first"]])


def fit_head(rows, values, known, width):
    """L2-regularized fractional logistic fit. Only fitting requires NumPy."""
    import numpy as np

    if not rows:
        raise ValueError("Empty development split")
    x = np.asarray([(1.0, *row["features"]) for row in rows], dtype=float)
    if x.shape[1] != width + 1 or not np.all(np.isfinite(x)) or np.max(abs(x)) > 1:
        raise ValueError("Bad feature matrix")
    weights = np.asarray(list(_weights(rows)))
    penalty = np.diag([0.0] + [RIDGE] * width)
    w = weights * np.asarray(known, dtype=float)
    y = np.asarray(values, dtype=float)
    if w.sum() <= 0 or not np.all((0 <= y) & (y <= 1)):
        raise ValueError("Missing or invalid targets")
    theta = np.zeros(x.shape[1], dtype=float)
    # One balanced pseudo-observation at the intercept keeps sparse folds finite.
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(x @ theta, -35, 35)))
        p0 = 1 / (1 + np.exp(-np.clip(theta[0], -35, 35)))
        grad = x.T @ (w * (p - y)) + penalty @ theta
        grad[0] += p0 - 0.5
        hess = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
        hess[0, 0] += p0 * (1 - p0)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(abs(step)) < 1e-9:
            return tuple(round(float(v), 10) for v in theta)
    raise ArithmeticError("Gain fit failed to converge")


def fit(rows, searches):
    return Model(
        fit_head(rows, [target(r, "read") for r in rows], [r["read_known"] for r in rows], len(FEATURES)),
        fit_head(searches, [target(r, "search") for r in searches],
                 [r["search_known"] for r in searches], len(SEARCH_FEATURES)),
        fit_head(rows, [1 - r["nonempty"] for r in rows], [1] * len(rows), len(FEATURES)))
