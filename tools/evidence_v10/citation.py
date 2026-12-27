"""Recover source spans, keeping a location distinct from a supported relation."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re
import unicodedata

from .context import compact, terms, words

_TYPOGRAPHY = str.maketrans({"’": "'", "‘": "'", "”": '"', "“": '"', "‑": "-", "‐": "-"})
_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"“])')
_RISK = re.compile(r"\b(?:not|never|no|neither|nor|denied|disputed|alleged|reportedly|possibly|"
                   r"rumoured|rumored|unconfirmed|unsuccessful|former|previously|later|instead)\b|n['’]t\b", re.I)


def safe(text):
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        return False
    try:
        text.encode("utf8")
    except UnicodeError:
        return False
    return True


def key(s):
    return unicodedata.normalize("NFC", compact(s)).translate(_TYPOGRAPHY).casefold()


def risk(s):
    return bool(_RISK.search(s))


def locations(value, text):
    """Literal surface matches in an already whitespace-compacted card, with stable offsets."""
    if not safe(value) or not words(value):
        return
    value = compact(value).translate(_TYPOGRAPHY)
    surface = text.translate(_TYPOGRAPHY)
    left = r"(?<!\w)" if value[0].isalnum() else ""
    right = r"(?!\w)" if value[-1].isalnum() else ""
    for m in re.finditer(left + re.escape(value) + right, surface, re.I):
        a, b = m.span()
        if value[0].isdigit() and re.search(r"(?:[+\-−]|\d[.,:/])$", surface[:a]):
            continue
        if value[-1].isdigit() and re.match(r"(?:[.,:/]\d|\s*[%‰])", surface[b:]):
            continue
        yield a, b


def has(value, text):
    return next(locations(value, text), None) is not None


def sentences(text):
    """Keep the original source spellings and offsets. Never join two cards."""
    pos = 0
    for mark in _BOUNDARY.finditer(text):
        if re.search(r"(?:\b[A-Z]|\b(?:Dr|Jr|Mr|Mrs|Ms|St|Prof|Sr|U\.S))\.$", text[:mark.start()]):
            continue
        yield pos, mark.start(), text[pos:mark.start()]
        pos = mark.end()
    if text[pos:]:
        yield pos, len(text), text[pos:]


@dataclass(frozen=True)
class Citation:
    id: int
    value: str
    quote: str
    # The statement is always copied from the cited card, never from a title.
    statement: str
    method: str


def locate(record, cards, field="value"):
    """Return (citation, failure). Context expansion needs an unambiguous source sentence."""
    if not isinstance(record, dict):
        return None, "record"
    ident, value, quote = (record.get(k) for k in ("id", field, "quote"))
    if type(ident) is not int or not 1 <= ident <= len(cards):
        return None, "id"
    if not safe(value) or not safe(quote):
        return None, "field"
    value, quote = compact(value), compact(quote)
    if len(value) > 200 or not terms(value):
        return None, "value"
    body = cards[ident-1].text
    found = list(locations(quote, body))
    if not found:
        return None, "source"
    # Check the value in the whole card too, so clipping the quoted text cannot
    # disguise a partial number, e.g. 12 instead of 12.5 or a missing minus sign.
    spans = list(locations(value, body))
    nested = [(u, v, a, b) for a, b in found for u, v in spans if a <= u and v <= b]
    if not nested:
        return None, "outside_quote"
    matches = set()
    for u, v, a, b in nested:
        statement = next((s for l, r, s in sentences(body) if l <= u and v <= r), "")
        if not statement or not terms(statement)-terms(value):
            continue
        source = body[a:b]
        if len(words(source)) <= len(words(value)) or not terms(source)-terms(value):
            method, source = "expanded", statement
        else:
            method = "literal" if source == quote and body[u:v] == value else "typography"
        matches.add(Citation(ident, body[u:v], source, statement, method))
    if len(matches) != 1:
        return None, "ambiguous" if matches else "no_context"
    return matches.pop(), ""


def _pairs(pairs):
    raw = dict(pairs)
    if len(raw) != len(pairs):
        raise ValueError("Duplicate field")
    return raw


def decode(reply):
    if reply.finish != "stop" or not safe(reply.text):
        return {}
    text = reply.text.strip()
    wrap = re.fullmatch(r"\x60{3}(?:json)?\s*(\{.*\})\s*\x60{3}", text, re.S)
    try:
        result = json.loads(wrap[1] if wrap else text, object_pairs_hook=_pairs)
    except (ValueError, RecursionError):
        return {}
    return result if isinstance(result, dict) else {}


@dataclass(frozen=True)
class Evidence:
    proposed: str
    links: tuple[Citation, ...] = ()
    final: Citation | None = None
    subject: str = ""
    relation: str = ""
    anchor: str = ""
    missing: str = ""
    query: str = ""
    faults: tuple[str, ...] = ()
    citation_errors: int = 0

    @property
    def status(self):
        if self.faults:
            return "partial" if self.links else "invalid"
        return self.proposed

    @property
    def repaired(self):
        return any(c.method != "literal" for c in self.links)


def grounded(subject, question, links):
    return bool(terms(subject)) and (has(subject, question) or any(
        key(subject) == key(c.value) and not risk(c.statement) for c in links))


def inspect(question, cards, reply):
    data = decode(reply)
    status = data.get("status")
    if status == "open":
        return Evidence("open")
    if status not in ("gap", "answer") or not isinstance(data.get("premises"), list):
        return Evidence("invalid", faults=("structure",))
    pending, faults = [], []
    for row in data["premises"]:
        cite, error = locate(row, cards)
        if error:
            faults.append(error)
        elif cite not in pending:
            pending.append(cite)
    citation_errors = len(faults)
    links = []
    cues = terms(question)
    while pending:
        for cite in pending:
            scope = cards[cite.id-1].title + " " + cite.statement
            if (terms(scope) & cues or any(has(c.value, scope) for c in links)):
                links.append(cite)
                pending.remove(cite)
                break
        else:
            faults.extend(["disconnected"] * len(pending))
            break

    def attr(k):
        return compact(data[k]) if safe(data.get(k)) else ""

    if status == "gap":
        anchor, missing, query = map(attr, ("anchor", "missing", "query"))
        if not anchor or not missing or not query:
            faults.append("plan")
        return Evidence(status, tuple(links), anchor=anchor, missing=missing, query=query,
                        faults=tuple(faults), citation_errors=citation_errors)

    final, error = locate(data, cards, "answer")
    subject, relation = attr("subject"), attr("relation")
    if error:
        faults.append("final_" + error)
    if not subject or not relation or not grounded(subject, question, links):
        faults.append("subject")
    if final:
        if key(subject) == key(final.value):
            faults.append("self_reference")
        if not (has(subject, final.statement) or has(subject, cards[final.id-1].title)):
            faults.append("unidentified")
        # A final statement may not be its own prerequisite.
        if not has(subject, question) and not any(
                key(c.value) == key(subject) and key(c.statement) != key(final.statement)
                and not risk(c.statement) for c in links):
            faults.append("circular")
        if any(key(c.value) == key(final.value) and key(c.statement) == key(final.statement)
               for c in links):
            faults.append("repeated_conclusion")
    return Evidence(status, tuple(links), final, subject, relation,
                    faults=tuple(faults), citation_errors=citation_errors)
