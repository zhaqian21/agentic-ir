"""The entire inference contract. No instance key, score labels, future text or tool handles."""
from dataclasses import dataclass
import re


def listing_cards(observation):
    """Infobox key lists may span physical lines. A failed query has no new cards."""
    from evidence_controller.controller import cards

    parts = re.split(r"(?m)(?=^  \d+[ ~] \S+  [\x22\x27])", observation)
    return cards("\n".join(p.strip("\r\n").replace("\n", " ") for p in parts[1:]))


@dataclass(frozen=True)
class Candidate:
    question: str
    search: str
    queries: tuple[str, ...]
    title: str
    section: str
    snippet: str
    facts: str
    headings: tuple[str, ...]
    rank: int
    seen_text: str
    opened: bool
    read_score: float
    search_score: float
    filled: bool = False
    external_text: str = ""
    search_features: tuple[float, ...] = ()


def candidate(question, history, search, choice):
    """Bind the existing proposal to the most recent visible row, never to an old rank."""
    from evidence_controller.controller import read_parts

    from .search import SearchState

    state = SearchState(question)
    queries, seen, external = [], [], []
    listing = None
    opened = False
    for t in history:
        if t.action.startswith("search_"):
            queries.append(t.query)
            listing = t.observation
            visible = listing_cards(listing)
            state.search(t.query, visible)
            for card in visible:
                seen.extend((card.title, card.snippet))
                if card.doc != choice.doc:
                    external.append(card.snippet)
        elif t.action.startswith("fetch_"):
            parts = list(read_parts(t.observation))
            state.fetch(parts)
            for doc, _, body in parts:
                if body:
                    seen.append(body)
                    opened |= doc == choice.doc
                    if doc != choice.doc:
                        external.append(body)
    if not listing or not 1 <= choice.rank <= 5 or not search.strip():
        return None
    matches = [r for r in listing_cards(listing) if r.rank == choice.rank]
    if len(matches) != 1 or matches[0].doc != choice.doc:
        return None
    card = matches[0]
    if choice.section not in ("", "infobox", *card.headings):
        return None
    soft = any(line.startswith(f"  {card.rank}~ {card.doc} ") for line in listing.splitlines())
    return Candidate(question, search, tuple(queries), card.title, choice.section, card.snippet,
                     card.keys, tuple(card.headings), card.rank, "\n".join(seen), opened,
                     choice.read_score, choice.proposed_score, soft, "\n".join(external),
                     state.features(search))


def nominate(question, turns, proposed, steps_left):
    """Keep v1's first nominee fixed, even when v2 ultimately declines the read."""
    from evidence_controller.controller import decide

    choice = decide(question, turns, proposed, steps_left=steps_left)
    if not choice.change:
        return None
    if proposed.kind != "search":
        return choice, None
    return choice, candidate(question, turns, proposed.text, choice)
