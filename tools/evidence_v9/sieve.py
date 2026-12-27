"""One isolated BM25 lookup on the existing SIEVE toolbox with an optional body read."""
from __future__ import annotations

from .context import Passage, read_rank
from .review import TOP_K


def collect(name, observation, fragments):
    wrapped = "<tool_response>\n" + observation + "\n</tool_response>"
    return tuple(Passage(s.doc, s.kind, s.text) for s in fragments(name, wrapped))


def supplement(workspace, query, k, previous, fragments, record):
    """Use a fresh episode state sharing the same engine. Record both dispatches."""
    if k != TOP_K or not query:
        raise ValueError("Expected a single focused lookup")
    tool = workspace["search_s"]
    if tool.ranking != "bm25" or tool.state.last_hits:
        raise ValueError("Expected a fresh BM25 workspace")
    args = {"query": query, "k": k}
    result = workspace.run("search_s", args)
    hits = tuple(tool.state.last_hits)
    record("search_s", args, result, hits)
    listing = collect("search_s", result, fragments)
    titles = [p for p in listing if p.kind == "title"]
    choice = read_rank(query, listing, previous)
    if not choice:
        return listing
    doc = titles[choice-1].source
    if hits.count(doc) != 1:
        return listing
    args = {"rank": hits.index(doc)+1, "section": "body"}
    result = workspace.run("fetch_s", args)
    record("fetch_s", args, result, (doc,))
    body = collect("fetch_s", result, fragments)
    return listing + tuple(p for p in body if p.source == doc and p.kind == "fetch")
