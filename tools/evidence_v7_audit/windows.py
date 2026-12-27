"""Small, extractive review packets. The diagnostic caller supplies a local tokenizer."""
from collections import Counter, deque
from dataclasses import dataclass
from math import log

from .probe import words

LIMIT = 128
STRIDE = 96
SLOTS = 4


@dataclass(frozen=True)
class Window:
    source: str
    text: str
    size: int


def windows(fragments, codec):
    """Only copy exact spans. Never concatenate parts of different observations."""
    seen = set()
    for fragment in fragments:
        if fragment.kind not in ("title", "snippet", "fetch", "extra"):
            raise ValueError("Expected a visible evidence fragment")
        tokens = codec.encode_ordinary(fragment.text)
        for start in range(0, len(tokens), STRIDE):
            block = tokens[start:start + LIMIT]
            while block:
                text = codec.decode_bytes(block).decode("utf-8", errors="ignore").strip()
                size = len(codec.encode_ordinary(text))
                if size <= LIMIT:
                    break
                block = block[:-1]
            if block and text and (fragment.source, text) not in seen:
                if text not in fragment.text:
                    raise ValueError("Non-extractive window")
                seen.add((fragment.source, text))
                yield Window(fragment.source, text, size)
            if start + len(block) >= len(tokens):
                break


def _contains(sequence, phrase):
    n = len(phrase)
    return n > 0 and any(sequence[i:i+n] == phrase for i in range(len(sequence)-n+1))


def select(material, question, last_query, draft):
    """Return the relevance-only and interleaved policies, with identical slot budgets."""
    items = tuple(material)
    keys = set(words(question)) | set(words(last_query))
    phrase = words(draft)
    tokens = [words(item.text) for item in items]
    matching = [keys.intersection(seq) for seq in tokens]
    counts = Counter(term for row in matching for term in row)
    weight = {k: 1 + log((len(items)+1)/(c+1)) for k, c in counts.items()}
    scores = [sum(weight[k] for k in sorted(row)) for row in matching]
    order = sorted(range(len(items)), key=lambda i: -scores[i])
    pools = {True: deque(), False: deque()}
    for i in order:
        pools[_contains(tokens[i], phrase)].append(items[i])
    mixed = []
    while len(mixed) < min(SLOTS, len(items)):
        for side in (True, False):
            if pools[side] and len(mixed) < SLOTS:
                mixed.append(pools[side].popleft())
    return tuple(items[i] for i in order[:SLOTS]), tuple(mixed)
