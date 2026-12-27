"""V10. One inherited blind call, optional bounded retrieval and explicit escalation."""
from __future__ import annotations

from dataclasses import dataclass

from .blind import EXTRA_BYTES, MAX_OUTPUT, TOP_K, independent
from .citation import Evidence, grounded, has, inspect, key, risk, safe, sentences
from .context import bytes_used, pack, query_key, target_query, terms
from .decision import (adjudicate, direct_cover, followup, scoped_answer, year_consensus)


@dataclass(frozen=True)
class Decision:
    answer: str
    reason: str
    evidence: Evidence | None = None
    gate: str = ""
    query: str = ""
    old_cards: int = 0
    added: int = 0
    ticket: tuple = ()
    escalated: bool = False


def _relevant(card, anchor, details):
    return any((has(anchor, card.title) or has(anchor, sentence)) and
               details & terms(sentence) for _, _, sentence in sentences(card.text))


def _covered(cards, anchor, details):
    return any((has(anchor, c.title) or has(anchor, s)) and details <= terms(s + " " + c.title)
               for c in cards for _, _, s in sentences(c.text))


def _append(question, cards, spans, ev, details):
    added = list(cards)
    seen = {key(c.text) for c in cards}
    pool = pack(question, (), new=spans, focus=ev.query, limit=EXTRA_BYTES*4)
    for c in pool:
        if key(c.text) in seen or not _relevant(c, ev.anchor, details):
            continue
        if bytes_used([*added, c]) <= bytes_used(cards)+EXTRA_BYTES:
            added.append(c)
            seen.add(key(c.text))
    return tuple(added)


def candidate_query(question, ev, cards, previous):
    if ev.proposed != "gap":
        return "no_gap", "", set()
    if not ev.links or not ev.missing or not ev.anchor or not ev.query:
        return "missing_link", "", set()
    if not grounded(ev.anchor, question, ev.links):
        return "unverified_anchor", "", set()
    if not any(not risk(link.statement) for link in ev.links):
        return "contested", "", set()
    q = target_query(ev.query, question, cards, ())
    details = terms(q) - terms(ev.anchor)
    if not q or not terms(ev.anchor) <= terms(q) or not details & (terms(ev.missing) | terms(question)):
        return "unfocused", "", set()
    if _covered(cards, ev.anchor, details):
        return "visible", "", details
    if any(terms(q) <= query_key(old) for old in previous):
        return "repeated", "", details
    return "admit", q, details


def run(question, draft, passages, previous, generate, lookup, *, confirm=None, fast=True):
    """Exactly replayable mode omits the optional fresh judge and returns its queued input.

    generate receives the original V9 independent prompt. No response from a different
    prompt may be reused. lookup must return newly displayed passages, never labels.
    """
    if not safe(draft):
        return Decision("", "missing")
    spans = tuple(passages)
    cards, messages = independent(question, spans)
    if not cards:
        return Decision(draft, "no_evidence")
    if fast and direct_cover(question, draft, cards):
        return Decision(draft, "direct", old_cards=len(cards))
    evidence = inspect(question, cards, generate(messages, MAX_OUTPUT))
    policy, proposed, details = candidate_query(question, evidence, cards, previous)
    comparison = cards
    query = ""
    if details:
        comparison = _append(question, cards, spans, evidence, details)
    if proposed:
        if _covered(comparison, evidence.anchor, details):
            policy = "recovered"
        else:
            query = proposed
            extra = tuple(lookup(query, TOP_K, spans))
            # Give fresh evidence first choice of the limited extension budget.
            comparison = _append(question, cards, extra+spans, evidence, details)
            policy = "searched"
    if comparison[:len(cards)] != cards or bytes_used(comparison) > bytes_used(cards) + EXTRA_BYTES:
        raise RuntimeError("Original evidence or byte budget changed")

    def result(reason, answer=draft, request=(), escalated=False):
        return Decision(answer, reason, evidence, policy, query, len(cards),
                        len(comparison)-len(cards), request, escalated)

    if evidence.status == "open":
        return result("open")
    if evidence.status == "invalid" and not evidence.final:
        return result("invalid")
    if evidence.status == "answer" and key(evidence.final.value) == key(draft):
        return result("agreement")
    if evidence.proposed == "gap" and policy not in ("visible", "repeated", "searched", "recovered"):
        return result("unproven_gap")
    fixed = scoped_answer(question, draft, comparison, evidence)
    if fixed:
        return result("replace_proven", fixed)
    fixed = year_consensus(question, draft, comparison, evidence)
    if fixed:
        return result("replace_consensus", fixed)
    ticket = followup(question, draft, comparison, evidence)
    if not ticket:
        return result(evidence.status if evidence.faults else "preserve")
    if confirm is None:
        return result("pending_check", request=ticket[0].messages)
    new = adjudicate(question, draft, evidence, ticket, confirm)
    return result("confirmed_change" if new else "no_change", new or draft, escalated=True)
