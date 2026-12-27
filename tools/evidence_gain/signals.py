"""Pre-action signals only. Query operators, field tags and ranking metadata are not names."""
from __future__ import annotations

import re
import unicodedata

from .context import Candidate

FIELD = re.compile(r"\[([A-Za-z_]+)\]")
OPERATORS = re.compile(r"\b(?:AND|OR|NOT|NEAR|IN|PHRASE)\b")
QUOTED = re.compile(r'"([^"\n]+)"')
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
GENERIC = frozenset("""
a an the to with who where when what whose which of in and or for is from was are be at on
by how has as it had have were that this not do does did about than also most same
title body tiab date infobox section after before between first last name
""".split())
LINKS = frozenset("of van von de del la du the da di and in".split())
# A new predicate is most useful when it constrains an existing subject.
PREDICATE = re.compile(r"(?:ed|ing|tion|ment|ship)$")
YEAR = re.compile(r"(?<!\w)(?:1\d{3}|20\d\d)(?!\w)")
FEATURES = (
    "rank", "fallback", "anchor_question", "anchor_query", "title_mentioned",
    "snippet_question", "section_question", "already_open", "facts", "intro", "broad_heading",
    "directory_size", "read_hint", "search_hint", "query_novelty", "query_known",
    "query_title", "new_focus", "repeated", "depth", "independent_anchor",
    "unverified_qualifier", "other_target", "shown_fact", "new_predicate",
)


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("“", '"').replace("”", '"')
    return text.replace("’", "'")


def tokens(text):
    return [s.casefold() for s in WORD.findall(clean(text))]


def words(text):
    return set(tokens(text)) - GENERIC


def fraction(subset, pool):
    return len(subset & pool) / max(1, len(subset))


def unfield(text):
    return OPERATORS.sub(" ", FIELD.sub(" ", clean(text)))


def phrase(text):
    return " ".join(tokens(text))


def present(fragment, normalized):
    return bool(fragment) and f" {fragment} " in f" {normalized} "


def named_spans(text):
    """Extract capitalized spans within a clause, including initials and name connectors."""
    for part in re.split(r'[,;()"|]|\b(?:AND|OR|NOT)\b', FIELD.sub("|", clean(text))):
        run = []
        for w in WORD.findall(part) + [""]:
            k = w.casefold()
            if w[:1].isupper() and (k not in GENERIC or w.isupper()):
                run.append(k)
            elif run and k in LINKS:
                run.append(k)
            else:
                while run and run[-1] in LINKS:
                    run.pop()
                if run:
                    yield " ".join(run)
                run = []


def protect(search, queries, seen):
    """Return the first protected search reason. 'seen' is previously displayed text."""
    old = tuple(phrase(s) for q in queries for s in
                re.split(r"\b(?:AND|OR|NOT)\b|[()|]", FIELD.sub("|", clean(q))))
    prior = set().union(*(words(q) for q in old))
    text = clean(search)
    bare = unfield(text)
    if not words(bare):
        return "empty-query"
    if set(YEAR.findall(bare)) - prior:
        return "new-year"

    def fresh(name):
        return bool(words(name)) and not any(present(name, q) for q in old)

    # Previously visible is different from previously queried. A newly read name
    # often identifies the next hop, even if the previous query was very similar.
    spans = list(named_spans(text))
    spans.extend(phrase(z) for z in QUOTED.findall(text))
    for block in re.split(r"\b(?:AND|OR|NOT)\b|[()]", text):
        for entity in re.findall(r"([^\[\]]+)\[(?:title|ti|tiab)\]", block, re.I):
            spans.append(phrase(entity))
    if any(fresh(s) and present(s, seen) for s in spans):
        return "visible-entity"
    if any(fresh(s) for s in spans):
        return "new-entity"
    if len(words(bare)) == 1 and any(w not in prior and len(w) >= 4 and present(w, seen)
                                     and not PREDICATE.search(w) for w in words(bare)):
        return "visible-term"
    old_quotes = {phrase(x) for q in queries for x in QUOTED.findall(clean(q))}
    if any(len(tokens(x)) >= 2 and phrase(x) not in old_quotes for x in QUOTED.findall(text)):
        return "exact-phrase"
    return ""


def entity_checks(c, core, question):
    """Don't let the result page supply the only evidence for its own identity."""
    sources = (question, *(phrase(unfield(q)) for q in c.queries))
    external = phrase(c.external_text)
    anchor = (c.opened or any(present(core, s) for s in sources)
              or (len(words(core)) >= 2 and present(core, external)))
    # A parenthesized person's name or season number distinguishes homonyms.
    qualifier = re.search(r"\s*\(([^()]+)\)\s*$", c.title)
    mismatch = False
    if qualifier:
        qualifiers = list(named_spans(qualifier[1]))
        if any(t.isdigit() for t in tokens(qualifier[1])):
            # An isolated number on an unrelated page cannot establish a season or edition.
            qualifiers.append(phrase(qualifier[1]))
        mismatch = any(not any(present(z, s) for s in (*sources, external)) for z in qualifiers)
    # A repeated request can still switch back to a different, earlier subject.
    clauses = re.split(r"\b(?:AND|OR|NOT)\b|[()]", clean(c.search))
    explicit = [s for block in clauses for s in re.findall(
        r'([^\[\]]+)\[(?:title|ti|tiab)\]', block, re.I)]
    requested = [words(unfield(s)) for s in explicit]
    other = any(t and not t <= words(c.title) for t in requested)
    return anchor, mismatch, other


def extract(c: Candidate):
    title = words(c.title)
    question = words(c.question)
    past = [words(unfield(q)) for q in c.queries]
    previous = set().union(*past)
    search = words(unfield(c.search))
    known = words(c.seen_text)
    fresh = search - previous
    reason = protect(c.search, c.queries, phrase(c.seen_text))
    label = words(c.facts if c.section == "infobox" else c.section)
    heading = phrase(c.section)
    core = phrase(re.sub(r"\s*\([^()]*\)\s*$", "", c.title))
    anchored, mismatch, other = entity_checks(c, core, phrase(c.question))
    fact_shown = (c.section == "infobox" and any(k.strip() and k.strip().casefold() + ":" in
                  c.snippet.casefold() for k in c.facts.split("·")))
    predicate = any(len(w) >= 6 and PREDICATE.search(w) for w in fresh)
    reason = (reason or ("other-target" if other else "") or
              ("ambiguous-page" if mismatch else "") or ("unconfirmed-page" if not anchored else ""))
    values = (
        1 / c.rank, c.filled, fraction(title, question), fraction(title, previous),
        present(core, phrase(c.question)), fraction(words(c.snippet) - title, question - title),
        fraction(label, question), c.opened, c.section == "infobox", not c.section,
        heading in {"history", "biography", "life", "career", "overview", "background"},
        min(len(c.headings) / 8, 1), c.read_score, c.search_score, len(fresh) / max(len(search), 1),
        fraction(fresh, known), fraction(title, search), bool(reason), search in past,
        min(len(past) / 10, 1), anchored, mismatch, other, fact_shown, predicate,
    )
    assert len(values) == len(FEATURES)
    return reason, tuple(round(float(v), 6) for v in values)
