"""Generate paired *one-tool* observations locally from a completed reference trace.

Uses PR #3's nomination code and the pinned SIEVE Fetch. Later nominations are
training opportunities only. Only the first nomination is actionable at inference.
"""
from .context import listing_cards, nominate
from .supervision import Witnesses, align


def pairs(episode, tag, example, units, by_id, on_search=None):
    from .search import SearchState
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    from agent_search.tools.base import EpisodeState
    from agent_search.tools.fetch.tool import Fetch
    from evidence_controller.adapter import parse_proposal, query_of
    from evidence_controller.controller import read_parts, Turn

    def parse(raw):
        return parse_tool_call(raw) or parse_alternate(raw)

    question = episode["question"]
    if question != example["question"] or example["id"] != episode["instance_id"].split("__", 1)[1]:
        raise ValueError("Mismatched original and structured question")
    gold = set(episode["gold_ids"])
    hops, _ = align(example, {doc: by_id[doc].title for doc in gold})
    observed = Witnesses(question, gold, hops)
    state = SearchState(question)
    turns, ranks = [], []
    stopped = False
    for n, t in enumerate(episode["trajectory"], 1):
        if t["action"] == "budget" or n >= 100:
            break
        opportunity, search = None, ""
        if t.get("finish_reason") != "length":
            proposal = parse_proposal(t["raw_output"], parse, tag)
            if proposal.kind == "search":
                search = proposal.text
                opportunity = nominate(question, turns, proposal, 101 - n)
        if t["action"] == "search_" + tag:
            actual = listing_cards(t["observation"])
            if (actual or " §[" in t["observation"]) and [c.doc for c in actual] != t["hit_ids"]:
                raise ValueError("Incomplete or ambiguous listing")
            if state.queries and search and on_search:
                on_search(n, state.features(search), observed.search_labels(actual))
            if opportunity:
                choice, x = opportunity
                if x is None:
                    raise ValueError("Invalid candidate")
                if len(ranks) < choice.rank or ranks[choice.rank - 1] != choice.doc:
                    raise ValueError("Stale rank")
                # Shadow tools have no handle to the original episode, policy or labels.
                shadow = EpisodeState(question=question, last_hits=list(ranks))
                fetch = Fetch().bind(shadow, units, by_id, {})
                result = fetch.run(dict(rank=choice.rank, section=choice.section))
                parts = list(read_parts(result))
                if len(parts) != 1 or parts[0][0] != choice.doc:
                    raise ValueError("Fetch resolved to a different document")
                yield n, not stopped, x, observed.compare(parts[0], actual), result
                stopped = True
            ranks = [c.doc for c in actual]
            state.search(query_of(t["args"]), actual)
            observed.observe_search(actual)
        elif t["action"] == "fetch_" + tag:
            parts = list(read_parts(t["observation"]))
            state.fetch(parts)
            observed.observe_fetch(parts)
        elif opportunity:
            raise ValueError("Model and recorded tool disagree")
        query = query_of(t["args"]) if t["action"].startswith("search_") else ""
        turns.append(Turn(t["action"], t["observation"], query))
