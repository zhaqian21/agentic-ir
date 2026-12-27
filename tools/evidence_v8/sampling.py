"""Design-time sampler. The review module must never import this file."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

SEED = "mu-fresh-v8-abc/42/"


@dataclass(frozen=True)
class Item:
    key: str
    text: str
    atoms: tuple[str, ...]

    @property
    def normalized(self):
        text = unicodedata.normalize("NFKC", self.text).casefold()
        return " ".join(re.findall(r"[^\W_]+", text))


def _order(key):
    return sha256((SEED + key).encode()).hexdigest()


def _atoms(items):
    return {x for q in items for x in q.atoms}


def _pack(pool, size, history, reserved):
    """Exhaustive over distinct terminal IDs. Minimize large overlaps first."""
    from itertools import combinations, product
    groups = {}
    for i, q in enumerate(pool):
        groups.setdefault(q.atoms[-1], []).append(i)
    overlap = [len(history.intersection(q.atoms)) for q in pool]
    tail = [int(q.atoms[-1] in history) for q in pool]
    dev = [len(reserved.intersection(q.atoms)) for q in pool]
    pair = [[len(set(a.atoms).intersection(b.atoms)) for b in pool] for a in pool]
    best = None
    for choice in combinations(groups.values(), size):
        for indices in product(*choice):
            if len({pool[i].normalized for i in indices}) != size:
                continue
            repeats = [pair[i][j] for i, j in combinations(indices, 2)]
            counts = Counter(a for i in indices for a in pool[i].atoms)
            cost = (max(repeats, default=0), max(counts.values()), -len(counts),
                    sum(repeats), max(overlap[i] for i in indices),
                    sum(overlap[i] for i in indices), sum(tail[i] for i in indices),
                    sum(dev[i] for i in indices), tuple(sorted(indices)))
            if best is None or cost < best:
                best = cost
    if best is None:
        raise ValueError("Not enough distinct four-hop endings")
    return [pool[i] for i in best[-1]]


def choose(items, seen, held, reserved, size=10):
    """Only question text, opaque IDs and their component IDs are required."""
    items = list(items)
    lookup = {q.key: q for q in items}
    if len(lookup) != len(items) or size < 1:
        raise ValueError("IDs must be unique and size must be positive")
    if set(held) & (set(seen) | set(reserved)):
        raise ValueError("Previously used holdout")
    forbidden = set(seen) | set(held) | set(reserved)
    blocked = _atoms(lookup[k] for k in held)
    earlier = _atoms(lookup[k] for k in seen)
    dev = _atoms(lookup[k] for k in reserved) - earlier
    texts = {lookup[k].normalized for k in forbidden}
    eligible = {h: [] for h in (2, 3, 4)}
    for q in items:
        h = len(q.atoms)
        if h not in eligible or q.key in forbidden or not q.normalized or q.normalized in texts:
            continue
        if len(set(q.atoms)) != h or blocked.intersection(q.atoms):
            continue
        eligible[h].append(q)
    for pool in eligible.values():
        pool.sort(key=lambda q: _order(q.key))
    chosen = _pack(eligible[4], size, earlier, dev)
    used = _atoms(chosen)
    texts.update(q.normalized for q in chosen)
    for h in (3, 2):
        taken = 0
        def key(q):
            return (len(earlier.intersection(q.atoms)), q.atoms[-1] in earlier,
                    len(dev.intersection(q.atoms)), _order(q.key))
        for q in sorted(eligible[h], key=key):
            if q.normalized in texts or used.intersection(q.atoms):
                continue
            chosen.append(q)
            used.update(q.atoms)
            texts.add(q.normalized)
            taken += 1
            if taken == size:
                break
        if taken != size:
            raise ValueError("Not enough independent shorter questions")
    chosen.sort(key=lambda q: _order("order/"+q.key))
    counts = [len(earlier.intersection(q.atoms)) for q in chosen]
    if used & blocked or len({q.atoms[-1] for q in chosen}) != 3*size:
        raise ValueError("Protected components or repeated terminal IDs")
    frequency = Counter(x for q in chosen for x in q.atoms)
    pair_overlaps = [len(set(a.atoms).intersection(b.atoms))
                     for i, a in enumerate(chosen) for b in chosen[:i]]
    meta = dict(seed=SEED, excluded=len(forbidden), history=len(seen), holdout=len(held),
                reserved=len(reserved), eligible={str(h): len(g) for h, g in eligible.items()},
                available_overlap={str(h): dict(sorted(Counter(str(len(earlier.intersection(q.atoms)))
                                   for q in g).items())) for h, g in eligible.items()},
                within_excess=9*size-len(used), within_max=max(frequency.values()),
                within_pairs=sum(bool(x) for x in pair_overlaps), within_pair_max=max(pair_overlaps),
                shared_dev=sum(len(dev.intersection(q.atoms)) for q in chosen),
                overlap=counts, shared_atoms=sum(counts), shared_final=sum(
                    q.atoms[-1] in earlier for q in chosen), atoms=len(used), shared_holdout=0,
                hops=[len(q.atoms) for q in chosen])
    return [q.key for q in chosen], meta
