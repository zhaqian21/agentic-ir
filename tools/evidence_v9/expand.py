"""Sample the incremental 70 items without reading labels, scores or model outputs."""
from collections import Counter
from hashlib import sha256
from .sampling import _atoms

SEED = "mu-v9-increment-70/42/"
QUOTAS = {2: 24, 3: 23, 4: 23}


def order(key):
    return sha256((SEED+key).encode()).hexdigest()


def extend(items, past, pilot, holdout, reserved):
    """Leave all previously unexposed holdout components untouched.

    In the scarce four-hop stratum only, an already exposed component is
    allowed, except in the final position. Fill strictly isolated seats first.
    """
    lookup = {q.key: q for q in items}
    past, pilot = set(past), set(pilot)
    if len(lookup) != len(items) or past & pilot or (past | pilot | set(reserved)) & set(holdout):
        raise ValueError("Overlapping or duplicate item IDs")

    def collect(keys):
        return _atoms(lookup[k] for k in keys)

    forbidden = past | pilot | set(holdout) | set(reserved)
    unavailable = {lookup[k].normalized for k in forbidden}
    old = collect(past)
    held = collect(holdout)
    previous = collect(pilot)
    earlier = old | previous
    dev = collect(reserved) - earlier
    if previous & held:
        raise ValueError("Pilot touches the protected pool")

    groups = {h: [] for h in QUOTAS}
    for q in items:
        h = len(q.atoms)
        if (h not in groups or q.key in forbidden or not q.normalized or q.normalized in unavailable
                or len(set(q.atoms)) != h or q.atoms[-1] in held):
            continue
        shared = held.intersection(q.atoms)
        if shared and (h != 4 or not shared <= old):
            continue
        groups[h].append(q)

    selected = []
    counts = Counter(a for k in pilot for a in lookup[k].atoms)
    finals = Counter(lookup[k].atoms[-1] for k in pilot)
    for h in (4, 3, 2):
        def priority(q):
            freqs = [counts[a] for a in q.atoms]
            final = q.atoms[-1]
            return (bool(held.intersection(q.atoms)), bool(max(freqs)), finals[final],
                    max(freqs), sum(freqs), len(held.intersection(q.atoms)),
                    len(earlier.intersection(q.atoms)), final in earlier,
                    len(dev.intersection(q.atoms)), order(q.key))

        for _ in range(QUOTAS[h]):
            pool = [q for q in groups[h] if q.normalized not in unavailable]
            if not pool:
                raise ValueError("Insufficient distinct unasked questions")
            q = min(pool, key=priority)
            selected.append(q)
            counts.update(q.atoms)
            finals.update([q.atoms[-1]])
            unavailable.add(q.normalized)

    selected.sort(key=lambda q: order("order/"+q.key))
    shared = [len(held.intersection(q.atoms)) for q in selected]
    known = [len(earlier.intersection(q.atoms)) for q in selected]
    if _atoms(selected) & (held - old) or any(
            len(q.atoms) != 4 and held.intersection(q.atoms) for q in selected):
        raise ValueError("Protected component exposed")
    return [q.key for q in selected], dict(
        seed=SEED, excluded=len(forbidden), history=len(past | pilot), holdout=len(holdout),
        eligible={str(k): len(pool) for k, pool in groups.items()},
        overlap=known, overlap_pilot=[len(previous.intersection(q.atoms)) for q in selected],
        held_overlap=shared, strict_increment=shared.count(0),
        prior_exposed=len(held & earlier), after_exposed=len(held & (earlier | _atoms(selected))),
        unexposed=len(held - earlier), held_endings=sum(q.atoms[-1] in held for q in selected),
        hops=[len(q.atoms) for q in selected],
        strict_100=len(pilot)+shared.count(0), distinct_100=len(counts),
        max_frequency_100=max(counts.values()), distinct_endings_100=len(finals))
