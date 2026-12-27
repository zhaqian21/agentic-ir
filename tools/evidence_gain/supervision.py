"""Offline, post-action labels only. Never imported by the live controller."""
from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def contains(text, phrase):
    return bool(phrase) and f" {phrase} " in f" {text} "


def align(example, support_titles):
    """Match each hop's annotated source by unique title, not by a guessed paragraph."""
    titles = defaultdict(list)
    for doc, title in support_titles.items():
        titles[" ".join(title.casefold().split())].append(doc)
    mapping = defaultdict(list)
    paragraphs = {p["idx"]: p for p in example["paragraphs"]}
    total = 0
    for hop in example["question_decomposition"]:
        para = paragraphs[hop["paragraph_support_idx"]]
        matches = titles[" ".join(para["title"].casefold().split())]
        span = normalize(hop["answer"])
        if len(matches) == 1 and span:
            mapping[matches[0]].append(span)
            total += 1
    return dict(mapping), total


def content(body, kind):
    """An infobox title line alone does not constitute a new fact."""
    if kind == "infobox":
        body = re.sub(r"^title=[^;]*(?:;\s*|$)", "", body)
    return normalize(body)


@dataclass(frozen=True)
class Labels:
    useful_read: int
    read_clue: int
    useful_search: int
    search_clue: int
    nonempty: int
    supporting: int
    new_support: int
    read_known: int
    search_known: int


class Witnesses:
    """Keep visible text and page accesses distinct, scoped to one trajectory."""
    def __init__(self, question, gold, hops):
        self.gold = set(gold)
        self.hops = hops
        self.seen = set()
        self.texts = {normalize(question)}
        self.answers = {s for spans in hops.values() for s in spans}
        self.known = {s for s in self.answers if contains(normalize(question), s)}

    def _add(self, text):
        if text:
            self.texts.add(text)
            self.known.update(s for s in self.answers - self.known if contains(text, s))

    def observe_search(self, listing):
        for c in listing:
            self.seen.add(c.doc)
            self._add(normalize(c.title))
            self._add(normalize(c.snippet))

    def observe_fetch(self, parts):
        for doc, kind, body in parts:
            self.seen.add(doc)
            self._add(content(body, kind))

    def clue(self, doc, text):
        return any(s not in self.known and contains(text, s) for s in self.hops.get(doc, ()))

    def search_labels(self, search):
        new = {c.doc for c in search} & (self.gold - self.seen)
        hit = any(self.clue(c.doc, normalize(c.snippet)) for c in search)
        unknown = self.gold - self.hops.keys()
        known = not any(c.doc in unknown and c.snippet for c in search)
        return dict(useful_search=int(bool(new) or hit), search_clue=int(hit),
                    new_support=int(bool(new)), search_known=int(known))

    def compare(self, read, search):
        """Score both alternatives without advancing the history on either path."""
        doc, kind, body = read
        text = content(body, kind)
        new_body = bool(text) and all(not contains(prev, text) for prev in self.texts)
        supporting = doc in self.gold
        return Labels(useful_read=int(supporting and new_body), read_clue=int(self.clue(doc, text)),
                      nonempty=int(bool(body)), supporting=int(supporting),
                      read_known=int(not new_body or doc in self.hops or not supporting),
                      **self.search_labels(search))
