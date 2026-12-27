"""Search-value signals independent of which page the read policy nominated."""
import re
from .signals import FIELD, QUOTED, clean, fraction, named_spans, unfield, words

SEARCH_FEATURES = (
    "word_count", "fresh_terms", "new_evidence", "new_recent", "from_question", "unsupported",
    "name", "new_name", "title_field", "exact", "compound", "repeat", "after_fetch",
    "depth", "pages", "seen_ratio",
)


class SearchState:
    """Streaming summary of the part of the trace that is already visible."""
    def __init__(self, question):
        self.question = words(question)
        self.queries = []
        self.seen = set()
        self.recent = set()
        self.pages = set()
        self.after_fetch = False

    def search(self, query, listing):
        self.queries.append(words(unfield(query)))
        self.recent = set()
        for card in listing:
            self.pages.add(card.doc)
            self.recent.update(words(card.title))
            self.recent.update(words(card.snippet))
        self.seen.update(self.recent)
        self.after_fetch = False

    def fetch(self, parts):
        self.recent = set()
        for doc, _, body in parts:
            if body:
                self.pages.add(doc)
                self.recent.update(words(body))
        self.seen.update(self.recent)
        self.after_fetch = True

    def features(self, query):
        raw = clean(query)
        current = words(unfield(raw))
        prior = set().union(*self.queries)
        fresh = current - prior
        names = set().union(*(words(x) for x in named_spans(raw)))
        count = max(len(current), 1)
        fields = {f.casefold() for f in FIELD.findall(raw)}
        values = (min(1, len(current) / 8), len(fresh) / count,
                  len(fresh & self.seen) / count, len(fresh & self.recent) / count,
                  len(fresh & self.question) / count, len(fresh - self.seen - self.question) / count,
                  fraction(current, names), bool(names & fresh), bool(fields & {"title", "ti", "tiab"}),
                  bool(QUOTED.search(raw)), bool(re.search(r"\b(?:AND|OR|NOT)\b", raw)),
                  current in self.queries, self.after_fetch, min(1, len(self.queries) / 10),
                  min(1, len(self.pages) / 20), fraction(current, self.seen))
        return tuple(round(float(v), 6) for v in values)
