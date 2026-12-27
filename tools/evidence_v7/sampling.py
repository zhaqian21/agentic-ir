"""Design-time sampler. The review module must never import this file."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import re
import unicodedata

SEED = "mu-fresh-v7-abc/42/"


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
    """Exact search on the small four-hop pool, including within-batch collisions."""
    marks = {v: 1 << i for i, v in enumerate(sorted(_atoms(pool)))}
    labels = {v: 1 << (len(marks)+i) for i, v in enumerate(sorted({q.normalized for q in pool}))}
    masks = [labels[q.normalized] | sum(marks[a] for a in q.atoms) for q in pool]
    overlap = [len(history.intersection(q.atoms)) for q in pool]
    tail = [int(q.atoms[-1] in history) for q in pool]
    dev = [len(reserved.intersection(q.atoms)) for q in pool]
    best = None

    def visit(remaining, selected):
        nonlocal best
        if len(selected) == size:
            cost = (max(overlap[i] for i in selected), sum(overlap[i] for i in selected),
                    sum(tail[i] for i in selected), sum(dev[i] for i in selected), selected)
            if best is None or cost < best:
                best = cost
            return
        for j, i in enumerate(remaining):
            if len(remaining) - j < size - len(selected):
                break
            visit([k for k in remaining[j+1:] if not masks[i] & masks[k]], (*selected, i))

    visit(list(range(len(pool))), ())
    if best is None:
        raise ValueError("No disjoint four-hop selection")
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
        for q in eligible[h]:
            if q.normalized in texts or (used | earlier | dev).intersection(q.atoms):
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
    if len(used) != 9*size or used & blocked:
        raise ValueError("Batch components collide")
    meta = dict(seed=SEED, excluded=len(forbidden), history=len(seen), holdout=len(held),
                reserved=len(reserved), eligible={str(h): len(g) for h, g in eligible.items()},
                available_overlap={str(h): dict(sorted(Counter(str(len(earlier.intersection(q.atoms)))
                                   for q in g).items())) for h, g in eligible.items()},
                overlap=counts, shared_atoms=sum(counts), shared_final=sum(
                    q.atoms[-1] in earlier for q in chosen), atoms=len(used), shared_holdout=0,
                hops=[len(q.atoms) for q in chosen])
    return [q.key for q in chosen], meta
