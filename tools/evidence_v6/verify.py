"""Advisory consistency checks over the prompt actually shown to the answerer."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from tools.evidence_v3.lexical import clean, concepts, names, normalized, present
from tools.evidence_v5.measure import fragments


@dataclass(frozen=True)
class Evidence:
    step: int
    doc: str
    kind: str
    text: str


@dataclass(frozen=True)
class Verdict:
    state: str
    reason: str
    witness: Evidence | None = None

    @property
    def review(self):
        return self.state in {"missing", "conflict"}


def evidence(history, prompt):
    n, odd = divmod(len(prompt) - 2, 2)
    if odd or n < 0 or n > len(history):
        raise ValueError("Unexpected message layout")
    for i, msg in enumerate(prompt[3::2], len(history) - n):
        if msg["role"] != "user":
            raise ValueError("Expected a tool observation")
        for f in fragments(history[i].name, msg["content"]):
            yield Evidence(i + 1, f.doc, f.kind, f.text)


# Preserve signs, decimals and numeric boundaries. Ignore thousands separators.
_TOKEN = re.compile(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)|[^\W_]+|[%$£€]")
_SENTENCE = re.compile(r"(?<=[.!?;])\s+|\n+")
_NEGATIVE = re.compile(r"\b(?:not|never|neither|without|except|no|excluding)\b", re.I)
_FAMILIES = (
    ({"annual", "annually", "yearly"}, {"month", "monthly"}, {"day", "daily"},
     {"hourly", "hour"}, {"week", "weekly"}),
    ({"median"}, {"mean", "average"}, {"total"}),
    ({"birth", "born", "birthplace"}, {"death", "died"}),
    ({"wife", "husband", "spouse"}, {"parent", "father", "mother"}, {"son", "daughter", "child"}),
    ({"before", "earlier"}, {"after", "later"}),
    ({"kilometers", "km", "kilometres"}, {"mile", "miles", "mi"}),
    ({"million"}, {"billion"}, {"thousand"}),
    ({"%", "percent", "percentage"}, {"$", "dollar", "dollars", "usd"},
     {"€", "eur", "euro", "euros"}, {"£", "pound", "pounds", "gbp"}),
)
_NOISE = {"time", "place", "name", "number", "following", "according", "also", "known"}
_REL = {"birth", "death", "author", "creator", "director", "producer", "spouse",
        "parent", "occupation", "release", "foundation", "role", "office", "award"}


def tokens(text):
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", clean(text).casefold().replace("−", "-"))
    return tuple(_TOKEN.findall(s))


def positions(needle, hay):
    for j in range(len(hay) - len(needle) + 1):
        if hay[j:j+len(needle)] == needle:
            yield j


def direction(question, sentence, start, size, subjects):
    """Check simple directed wh-questions only when both participants are explicit."""
    q, h = tokens(question), tokens(sentence)
    if len(q) < 3 or q[0] not in {"who", "whom", "what", "which"}:
        return ""
    # Only one unambiguous verb and argument. Do not infer a role from word
    # order in relative clauses, lists or compound sentences.
    if set(h) & {"and", "or", "while", "who", "whom", "that", "which"}:
        return ""
    if q[1] in {"is", "are", "was", "were", "has", "have"}:
        if q[3:4] != ("by",):
            return ""
        verb, agent = q[2], False
    elif q[1] in {"did", "does", "do"}:
        verb, agent = q[-1], False
    elif q[1].endswith("ed") or q[1] in {"wrote", "beat", "met", "built", "won", "led"}:
        verb, agent = q[1], True
    else:
        return ""
    forms = {verb, verb + "d", verb + "ed", verb + "s"}
    verbs = [j for j, word in enumerate(h) if word in forms]
    if len(verbs) != 1:
        return ""
    v = verbs[0]
    passive = h[v+1:v+2] == ("by",)
    for name in subjects:
        participant = tokens(name)
        if not participant or not list(positions(participant, q)):
            continue
        for p in positions(participant, h):
            if (start + size <= v < p) or (p + len(participant) <= v < start):
                if ((start < v) != passive) != agent:
                    return "direction"
    return ""


def scope(question, answer, sentence, start, length):
    """Use the nearest explicit qualifier in the same sentence.

    Two different possible scopes, a missing qualifier or opposite polarity
    with no reliable binding require review or a weaker mention.
    """
    q, a = set(tokens(question)), set(tokens(answer))
    if bool(_NEGATIVE.search(question)) != bool(_NEGATIVE.search(sentence)):
        return "polarity"
    h = tokens(sentence)
    missing = False
    for family in _FAMILIES:
        wanted = {i for i, group in enumerate(family) if group & q}
        if not wanted:
            wanted = {i for i, group in enumerate(family) if group & a}
        if not wanted:
            continue
        if len(wanted) != 1:
            missing = True
            continue
        near = [(max(0, start-j, j-start-length+1), i)
                for j, word in enumerate(h) for i, group in enumerate(family) if word in group]
        if not near:
            missing = True
            continue
        gap = min(near)[0]
        closest = {kind for dist, kind in near if dist == gap}
        if len(closest) != 1:
            missing = True
        elif closest.isdisjoint(wanted):
            return "scope"
    dates = {w for w in q if re.fullmatch(r"(?:1[0-9]|20)\d{2}", w)}
    if dates and not dates.issubset(h):
        missing = True
    return "uncertain" if missing else ""


def check(question, candidate, items):
    """A local, inspectable witness is weaker than a complete multi-hop proof.

    There is no forced stop, automatic edit, new generation or gold lookup.
    A title alone can establish a mention but never a supported relation.
    """
    items = tuple(items)
    needle = tokens(candidate)
    if not needle:
        return Verdict("missing", "empty")
    query = concepts(question) - concepts(candidate) - _NOISE
    required = query & _REL
    titles = defaultdict(set)
    for item in items:
        if item.kind == "title":
            titles[item.doc].add(normalized(item.text))
    subjects = {n for n in names(question) if concepts(n) & query}
    # A bridge must occur as a known document title inside a separate sentence
    # anchored to a question subject. Never concatenate arbitrary evidence.
    bridges = set()
    candidates = {t for group in titles.values() for t in group if len(t.split()) > 1}
    for item in items:
        if item.kind == "title":
            continue
        for sentence in _SENTENCE.split(item.text):
            text = normalized(sentence)
            if any(present(n, text) or n in titles[item.doc] for n in subjects):
                bridges.update(t for t in candidates if t not in titles[item.doc] and present(t, text))
    weak, mismatch, linked = None, None, None
    for item in items:
        if next(positions(needle, tokens(item.text)), None) is None:
            continue
        weak = weak or Verdict("mention", "span_only", item)
        if item.kind == "title":
            continue
        for sentence in _SENTENCE.split(item.text):
            for start in positions(needle, tokens(sentence)):
                span = Evidence(item.step, item.doc, item.kind, sentence)
                text = normalized(sentence)
                context = concepts(sentence) & query
                named = any(present(n, text) or n in titles[item.doc] for n in subjects)
                bridged = bool(bridges & titles[item.doc])
                anchored = named or bridged or len(context - _REL) >= 2
                if not anchored:
                    continue
                result = (direction(question, sentence, start, len(needle), subjects)
                          or scope(question, candidate, sentence, start, len(needle)))
                if result in ("scope", "polarity", "direction"):
                    mismatch = mismatch or Verdict("conflict", result, span)
                elif (not result and (context & required if required else context)
                      and (context - set().union(*(concepts(n) for n in subjects)))):
                    linked = linked or Verdict("linked", "bridge" if bridged and not named else "direct", span)
    if linked and mismatch:
        return Verdict("mention", "mixed", linked.witness)
    return linked or mismatch or weak or Verdict("missing", "no_visible_span")
