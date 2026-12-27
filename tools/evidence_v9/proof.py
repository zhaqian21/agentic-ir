"""Verify evidence origin, prerequisite connectivity and target identity without annotations."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import unicodedata
from .context import compact, terms, words


@dataclass(frozen=True)
class Link:
    id: int
    value: str
    quote: str


@dataclass(frozen=True)
class Finding:
    status: str
    reason: str
    premises: tuple[Link, ...] = ()
    subject: str = ""
    relation: str = ""
    final: Link | None = None
    missing: str = ""
    anchor: str = ""
    query: str = ""


def key(text):
    return unicodedata.normalize("NFC", compact(text)).casefold()


def _safe(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        return False
    try:
        value.encode("utf8")
    except UnicodeError:
        return False
    return True


def _exact_span(needle, context):
    """Check atomic boundaries, including signed, grouped and percentage values."""
    phrase, body = (unicodedata.normalize("NFC", compact(v)) for v in (needle, context))
    if not words(phrase):
        return False
    left = r"(?<!\w)" if phrase[0].isalnum() else ""
    right = r"(?!\w)" if phrase[-1].isalnum() else ""
    for m in re.finditer(left + re.escape(phrase) + right, body):
        if phrase[0].isdigit() and re.search(r"(?:[+\-−]|\d[.,])$", body[:m.start()]):
            continue
        if phrase[-1].isdigit() and re.match(r"(?:[.,]\d|[%‰])", body[m.end():]):
            continue
        return True
    return False


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate response field")
    return obj



def matches(phrase, text):
    return bool(terms(phrase)) and _exact_span(key(phrase), key(text))


def _locate(data, cards, label):
    if not isinstance(data, dict):
        return None
    i, value, quote = data.get("id"), data.get(label), data.get("quote")
    if (type(i) is not int or not 1 <= i <= len(cards)
            or not _safe(value) or not _safe(quote)):
        return None
    value, quote = compact(value), compact(quote)
    if (len(value) > 200 or len(words(value)) >= len(words(quote))
            or not _exact_span(quote, cards[i-1].text) or not _exact_span(value, quote)):
        return None
    return Link(i, value, quote)


def _rooted(question, premises, cards):
    """Link a cited premise to question terms or an already grounded bridge value.

    Only the stated quote and its visible title are used. An unrelated bridge
    elsewhere in the same document does not by itself connect an entity.
    """
    active = terms(question)
    waiting = list(premises)
    known = []
    while waiting:
        for p in waiting:
            title = cards[p.id-1].title
            if (terms(p.quote + " " + title) & active or
                    any(matches(v, p.quote) or matches(v, title) for v in known)):
                known.append(p.value)
                waiting.remove(p)
                break
        else:
            return False
    return True


def _inspect(data, cards, question, initial):
    if not isinstance(data, dict):
        return Finding("invalid", "structure")
    status = data.get("status")
    if status == "open":
        return Finding("open", "unresolved")
    if status != "answer" and not (initial and status == "gap"):
        return Finding("invalid", "status")
    links = data.get("premises")
    if not isinstance(links, list):
        return Finding("invalid", "premises")
    checked = tuple(_locate(p, cards, "value") for p in links)
    if any(p is None for p in checked):
        return Finding("invalid", "premise_citation")
    if not _rooted(question, checked, cards):
        return Finding("invalid", "unlinked_premise")
    if status == "gap":
        if not all(_safe(data.get(k)) for k in ("missing", "anchor", "query")):
            return Finding("invalid", "incomplete_plan")
        return Finding("gap", "one_missing", checked,
                       missing=compact(data["missing"]), anchor=compact(data["anchor"]),
                       query=compact(data["query"]))
    if not all(_safe(data.get(k)) for k in ("subject", "relation")):
        return Finding("invalid", "missing_target")
    last = _locate(data, cards, "answer")
    if not last:
        return Finding("invalid", "final_citation")
    subject, relation = compact(data["subject"]), compact(data["relation"])
    arguments = dict(subject=subject, relation=relation, final=last)
    # A value cannot nominate itself as proof of an ungrounded target.
    # Repeating the conclusion with a different field label proves no selector.
    identified = matches(subject, question) or any(
        key(subject) == key(p.value) and key(p.value) != key(last.value)
        and bool(terms(p.quote) - terms(last.quote)) for p in checked)
    if not identified:
        return Finding("blocked", "unproven_subject", checked, **arguments)
    if not (matches(subject, last.quote) or matches(subject, cards[last.id-1].title)):
        return Finding("blocked", "subject_not_in_source", checked, **arguments)
    if any(key(p.value) == key(last.value) and p.id == last.id and key(p.quote) == key(last.quote)
           for p in checked):
        return Finding("blocked", "circular_premise", checked, **arguments)
    return Finding("answer", "verified", checked, **arguments)


def parse(reply, cards, question, *, initial):
    if reply.finish != "stop":
        return Finding("invalid", "rejected" if reply.finish == "rejected" else "unfinished")
    if not _safe(reply.text):
        return Finding("invalid", "empty")
    text = reply.text.strip()
    fenced = re.fullmatch(r"\x60{3}(?:json)?\s*(\{.*\})\s*\x60{3}", text, re.S)
    try:
        data = json.loads(fenced[1] if fenced else text, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return Finding("invalid", "json")
    return _inspect(data, cards, question, initial)
