"""Single-intervention read policy for SIEVE. Only takes displayed text and the proposed action."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import re

VERSION = "read-once-v1"
THRESHOLD = 0.65
MARGIN = 0.15
COST = 0.10
MAX_RANK = 5
_FUNCTION_WORDS = set(
    "a an and are as at be by can did do does for from had has have he her his how i in into is it "
    "its many name of on or she than that the their then there these they this to was were what when "
    "where which who whom whose why will with year tiab ti title body".split()
)
_CARD = re.compile(
    r"^  (\d+)[ ~] (\S+)  (.*?)  §\[(.*?)\]  ib\[(.*?)\]  matched: [^\n]*?(?:  » (.*))?$"
)
_FETCH = re.compile(r"(?m)^  \[([^\s\]]+) §(.+?)\]  ")
_DATE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2})\b")
_MONTH = re.compile(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I)
# Question cues and possible section/infobox cues, not corpus-specific IDs.
_RELATIONS = (
    ("birth", "born birth birthplace", "biography life childhood early born birth birthplace"),
    ("death", "die died death buried", "death died later life burial legacy"),
    ("family", "spouse married wife husband father mother son daughter parents", "personal family life marriage spouse children parent"),
    ("role", "role character played star starring portrayed actor actress cast", "cast role character characters main starring actor actors"),
    ("creator", "written wrote author creator created director directed producer produced founder founded", "author writer creator founder history production development directed director producer credits"),
    ("music", "song music band singer album released composer", "music track listing personnel career discography singles released artist"),
    ("place", "where city country state county capital located location river", "geography location country state city region course source mouth place map"),
    ("time", "when year date century", "history date years release founded opened chronology"),
    ("sport", "sport team league player club played championship", "team club career players season honours"),
    ("work", "job occupation office served position profession", "occupation career work positions office awards"),
    ("count", "number many population amount", "statistics population demographics totals"),
)


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _FUNCTION_WORDS


def ratio(a, b):
    return len(a & b) / max(1, len(a))


def norm(s):
    return " ".join(s.casefold().split())


@dataclass(frozen=True)
class Turn:
    action: str
    observation: str
    query: str = ""


@dataclass(frozen=True)
class Proposal:
    kind: str
    text: str = ""
    rank: int = 0
    section: str = ""


@dataclass(frozen=True)
class Card:
    rank: int
    doc: str
    title: str
    headings: tuple[str, ...]
    keys: str
    snippet: str


@dataclass(frozen=True)
class Decision:
    change: bool
    reason: str
    rank: int = 0
    doc: str = ""
    section: str = ""
    read_score: float = 0.0
    proposed_score: float = 0.0
    relation: str = ""
    components: tuple[float, ...] = ()


def cards(observation):
    result = []
    for line in observation.splitlines():
        m = _CARD.fullmatch(line)
        if not m:
            continue
        rank, doc, title, headings, keys, snippet = m.groups()
        try:
            title = ast.literal_eval(title)
        except (SyntaxError, ValueError):
            continue
        if not isinstance(title, str):
            continue
        names = tuple(x.strip() for x in headings.split("·")
                      if x.strip() and "…" not in x and x.strip() not in {"-", "..."})
        result.append(Card(int(rank), doc, title, names, keys, snippet or ""))
    return result


def read_parts(text):
    matches = list(_FETCH.finditer(text))
    for j, m in enumerate(matches):
        end = matches[j + 1].start() if j + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        name = re.sub(r" \(read from (?:rank |an earlier listing, doc ).*\)$", "", m[2])
        ok = bool(body) and not body.startswith(("ERROR:", "(no facts on this document:"))
        yield m[1], norm(name), body if ok else ""


def relations(question):
    tokens = set(re.findall("[a-z]+", question.lower()))
    return [(name, set(targets.split())) for name, cues, targets in _RELATIONS if tokens & set(cues.split())]


def type_mismatch(question, answer):
    q, a = norm(question), norm(answer)
    if not a or a in {"unknown", "unanswerable", "unanswerable from the corpus", "not found"}:
        return True
    if re.search(r"\b(?:what|which|on what) date\b", q):
        return not (_MONTH.search(a) or re.search(r"\d+[-/.]\d+[-/.]\d+", a))
    if re.search(r"\b(?:what|which) year\b", q):
        return not _DATE.search(a)
    if re.search(r"\bhow many\b", q):
        return not re.search(r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", a)
    return False


def decide(question, history, proposal, *, changed=False, steps_left=100, room=True):
    """Return one possible read. No gold fields, future steps, corpus handles, or model calls."""
    if changed or steps_left < 2 or not room or (history and history[-1].action == "budget"):
        return Decision(False, "guard")
    if proposal.kind not in {"search", "answer", "fetch"}:
        return Decision(False, "unparsed")
    targets = relations(question)
    if not targets:
        return Decision(False, "unclear-need")

    latest = []
    queries, fresh, seen, attempts, opened = [], [], set(), set(), set()
    read_words, lengths = set(), []
    for t in history:
        if t.action.startswith("search"):
            latest = cards(t.observation)
            queries.append(words(t.query))
            if latest:
                clues = {(item.doc, norm(item.snippet)) for item in latest}
                fresh.append(1 - ratio(clues, seen))
                seen.update(clues)
        elif t.action.startswith("fetch"):
            for doc, section, body in read_parts(t.observation):
                attempts.add((doc, section))
                if body:
                    opened.add((doc, section))
                    read_words.update(words(body))
                    lengths.append(len(body.split()))
    if not latest or not queries:
        return Decision(False, "no-visible-card")
    if proposal.kind == "fetch":
        requested = next((c for c in latest if c.rank == proposal.rank), None)
        if requested is None or (requested.doc, norm(proposal.section)) not in attempts:
            return Decision(False, "preserve-read")
    if proposal.kind == "answer" and not type_mismatch(question, proposal.text):
        return Decision(False, "preserve-answer")

    context = words(question) | read_words | queries[-1]
    query_terms = set().union(*queries)
    fresh_rate = sum(fresh[-2:]) / max(1, len(fresh[-2:]))
    if proposal.kind == "search":
        proposed = words(proposal.text)
        if not proposed or not proposal.text.strip():
            return Decision(False, "unparsed")
        novelty = 1 - ratio(proposed, query_terms)
        relation_match = max(float(bool(proposed & hints)) for _, hints in targets)
        current = 0.35 * novelty + 0.35 * relation_match + 0.30 * fresh_rate - COST * 0.25
        if novelty >= 0.5 and proposed & (words(question) | read_words) and fresh_rate > 0.5:
            return Decision(False, "new-search")
    else:
        # A demonstrably ill-typed answer or a repeated read lacks new support.
        current = 0.0
    options = []
    for item in latest:
        if not 1 <= item.rank <= MAX_RANK:
            continue
        title = words(item.title)
        anchor = ratio(title, context)
        if not title or anchor < 0.5:
            continue
        if (item.doc, "body") in opened:
            continue
        choices = [(h, words(h)) for h in item.headings]
        if item.keys and item.keys != "-":
            choices.append(("infobox", words(item.keys)))
        if not any(d == item.doc for d, _ in attempts):
            choices.append(("", words(item.snippet)))
        for section, hints in choices:
            if (item.doc, norm(section)) in attempts:
                continue
            if not section and any(x[0] == item.doc for x in opened):
                continue
            for relation, target in targets:
                overlap = target & hints
                if not overlap:
                    continue
                match = 1.0 if section else 0.65
                novelty = 1 - ratio(hints | words(item.snippet), read_words)
                rank_signal = 1 / item.rank
                length = sorted(lengths)[len(lengths) // 2] if lengths else 300
                cost = 0.1 if section == "infobox" else min(1.0, length / 1200)
                components = (anchor, match, novelty, rank_signal, cost)
                score = 0.35 * anchor + 0.35 * match + 0.20 * novelty + 0.10 * rank_signal - COST * cost
                options.append((score, item, section, relation, components))
    if not options:
        return Decision(False, "no-supported-section")
    score, item, section, relation, components = max(options, key=lambda x: x[0])
    changed = score >= THRESHOLD and score - current >= MARGIN
    return Decision(changed, "read" if changed else "margin", item.rank, item.doc, section,
                    round(score, 6), round(current, 6), relation, tuple(round(x, 5) for x in components))
