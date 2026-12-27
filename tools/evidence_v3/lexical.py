"""Lexical cues for explicit needs and search constraints. No corpus vocabulary."""
from __future__ import annotations

import re
import unicodedata


_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_FIELD = re.compile(r"\[([a-zA-Z_]+)\]")
_OPERATOR = re.compile(r"\b(?:AND|OR|NOT|NEAR)\b")
_QUOTE = re.compile(r'"([^"\n]+)"')
_LINK = frozenset("a of the da de di del van von la du in".split())
QUESTION_WORDS = frozenset("who what when where which how whom whose why".split())
_STOP = frozenset("""
a an the to for who which whom whose what of by or and this it is as on how do did
does had has be been into with in from at about that are was than after before can
not will have many were its them his her which also their between same most
""".split())
# Alias only the information type or predicate, never a particular subject or value.
_GROUPS = (
    "time when year date dates years",
    "place where location locations located place",
    "birth born birthday birthdate",
    "death died die deceased",
    "author authors write writing written writer writers wrote",
    "creator created create creators",
    "director directors directed directing",
    "producer producers produced produce",
    "spouse spouses marriage married marry wife husband",
    "parent parents mother father",
    "occupation job profession occupations",
    "release released releases",
    "foundation founded founding established establishment",
    "role roles portray portrayed playing played character characters cast",
    "team teams club clubs",
    "city cities", "country countries", "state states", "county counties",
    "office offices", "award awards", "name names named",
)
_ALIAS = {w: group.split()[0] for group in _GROUPS for w in group.split()}


def clean(text):
    return unicodedata.normalize("NFKC", text).replace("’", "'").replace("“", '"').replace("”", '"')


def normalized(text):
    return " ".join(t.casefold().removesuffix("'s") for t in _WORD.findall(clean(text)))


def bare(query):
    return _OPERATOR.sub(" ", _FIELD.sub(" ", clean(query)))


def terms(text):
    return frozenset(normalized(text).split()) - _STOP


def concepts(text):
    return {_ALIAS.get(t, t) for t in terms(text)}


def present(span, text):
    """Both arguments must already be normalized. Do not join different sources."""
    return bool(span) and f" {span} " in f" {text} "


def names(text):
    """Contiguous proper-name spans with connectors. Split clauses before grouping."""
    for part in re.split(r"[,;:()\[\]|.?!\n\"=]|\b(?:AND|OR|NOT)\b", clean(text)):
        chunk = []
        for w in [*_WORD.findall(part), ""]:
            word = w.casefold().removesuffix("'s")
            if w[:1].isupper() and word not in QUESTION_WORDS and (word not in _STOP or w.isupper()):
                chunk.append(word)
            elif chunk and word in _LINK:
                chunk.append(word)
            else:
                while chunk and chunk[-1] in _LINK:
                    chunk.pop()
                if chunk:
                    yield " ".join(chunk)
                chunk = []


def clauses(query):
    return tuple(normalized(t) for t in re.split(r"\b(?:AND|OR|NOT)\b|[()|]", _FIELD.sub("|", clean(query)))
                 if normalized(t))


def evidence_names(text):
    """Reject ambiguous spans ending at a key delimiter in flattened key-value text.

    Without field separators, 'value Next Key:' has no recoverable boundary.
    Keep separately delimited values; never guess which words belong to a key.
    """
    raw = clean(text)
    for segment in re.finditer(r"[^,;:()\[\]|.?!\n\"=]+", raw):
        if segment.end() < len(raw) and raw[segment.end()] in ":=":
            continue
        yield from names(segment[0])


def protect(query, k, past):
    """A new name, literal, date or field can change retrieval even with familiar words."""
    raw = clean(query)
    if not terms(bare(raw)):
        return "invalid"
    if not past:
        return "initial"
    exact = [old for old in past if old.query.strip() == query.strip()]
    if exact and k not in {old.k for old in exact}:
        return "resized"
    if exact:
        return ""
    prior = [p for old in past for p in clauses(old.query)]
    searched = set().union(*(terms(bare(old.query)) for old in past))
    fresh = terms(bare(raw)) - searched
    if any(w.isdigit() for w in fresh):
        return "new-number"
    if any(terms(z) and not any(present(z, p) for p in prior) for z in names(raw)):
        return "new-name"
    old_quotes = {normalized(q) for old in past for q in _QUOTE.findall(clean(old.query))}
    if any(normalized(q) not in old_quotes for q in _QUOTE.findall(raw)):
        return "new-phrase"
    if _FIELD.search(raw) or re.search(r"\bNOT\b|\*|\bdate\[", raw, re.I):
        return "constraint"
    if re.search(r"\b(?:AND|OR)\b", raw) and not any(
            _OPERATOR.findall(q.query) == _OPERATOR.findall(raw) for q in past):
        return "new-operator"
    if fresh:
        return "new-term"
    return ""
