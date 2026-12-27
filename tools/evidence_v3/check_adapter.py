"""Optional integration test. Needs the pinned SIEVE and the v1 proposal package, no data."""
from __future__ import annotations

from types import SimpleNamespace

from .sieve import EvidencePolicy, display, tool


def check():
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    from agent_search.tools.budgets import LISTING_INFOBOX_KEYS, LISTING_SECTIONS
    from agent_search.tools.common import structure_str

    def parse(raw):
        return parse_tool_call(raw) or parse_alternate(raw)

    headings = ["Area " + str(i) for i in range(LISTING_SECTIONS + 1)]
    keys = ["Key " + str(i) for i in range(LISTING_INFOBOX_KEYS + 1)]
    sec, key = structure_str(headings, keys)
    text = f"  2  item  'Test item'  §[{sec}]  ib[{key}]  matched: body  » Excerpt"
    shown, = display("header\n" + text)
    if (shown.keys != tuple(keys[:LISTING_INFOBOX_KEYS or None]) or
            shown.headings != tuple(headings[:LISTING_SECTIONS or None])):
        raise ValueError("Incorrect display cutoff")

    listing = ("search: example\n  1  ref  'Arctic Rain'  §[Writers·Criticism]  "
               "ib[Author·Illustrator]  matched: title  » A novel.")
    cases = 0
    for tag in ("s", "bqlds", "bqldos"):
        name = "search_" + tag
        prior = [SimpleNamespace(name=name, observation=listing, args={"query": "Arctic Rain"})]
        for mode in ("observe", "apply"):
            for question, query, expected in [
                ("Who wrote Arctic Rain?", "Arctic Rain", ("fetch_" + tag, {"rank": 1, "section": "infobox"})),
                ("Who wrote Arctic Rain?", '"Robin Castle"', (name, {"query": '"Robin Castle"'})),
                ("How are Arctic Rain and River Bay connected?", "Arctic Rain",
                 (name, {"query": '"river bay"', "k": 5})),
            ]:
                raw = tool(name, {"query": query})
                base = SimpleNamespace(propose=lambda task, steps: raw)
                events = []
                policy = EvidencePolicy(base, parse, events.append, tag=tag, mode=mode)
                result = policy.propose(SimpleNamespace(query=question), prior)
                if (len(events) != 1 or parse(events[0].replacement) != expected or
                        result != (raw if mode == "observe" else events[0].replacement)):
                    raise ValueError("Unexpected tool or unfaithful observation")
                cases += 1
    return cases


if __name__ == "__main__":
    print("Verified displayed structure and", check(), "parser/adapter cases.")
