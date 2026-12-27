"""Label-free single body nominations. These probes never modify a live trajectory."""
from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Fragment:
    source: str
    kind: str
    text: str


def words(text):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def nominations(fragments, opened):
    """Return the first unseen title and an independently mentioned title, if any.

    Source keys are opaque equality handles. The candidates only see fragments
    retained in the final prompt. No score data or unseen corpus text is used.
    """
    material = tuple(fragments)
    observed = set(opened)
    titles = {}
    for f in material:
        if f.kind in ("fetch", "extra"):
            observed.add(f.source)
        elif f.kind == "title" and words(f.text):
            titles.setdefault(f.source, words(f.text))
    unseen = {doc: title for doc, title in titles.items() if doc not in observed}
    by_first = defaultdict(list)
    for doc, title in unseen.items():
        if len(title) >= 2:
            by_first[title[0]].append((doc, title))
    references = defaultdict(set)
    for f in material:
        if f.kind not in ("fetch", "extra", "snippet"):
            continue
        seq = words(f.text)
        for i, token in enumerate(seq):
            for doc, title in by_first.get(token, ()):
                if doc != f.source and seq[i:i+len(title)] == title:
                    references[doc].add(f.source)
    first = next(iter(unseen), None)
    linked = max((doc for doc in unseen if references.get(doc)),
                 key=lambda doc: len(references[doc]), default=None)
    return first, linked
