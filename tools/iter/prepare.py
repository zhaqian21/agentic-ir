"""Prepare both full corpora and deterministic, question-only pilot files offline."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from fetch import ROOT, SOURCES, targets, verify


WIKI_ROWS = 11_215_099
BCP_ROWS = 100_195
PILOT = {"infoseek": 27, "bcp": 73}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(root, *groups):
    for path, spec, _ in targets(root, groups):
        verify(path, spec)
        yield path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, content):
    """Refuse to change an existing selection or receipt."""
    if path.exists():
        require(path.read_bytes() == content, f"existing file differs: {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(content)


def emit_json(path, data):
    save(path, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


def tsv(rows):
    buf = io.StringIO(newline="")
    csv.writer(buf, delimiter="\t", lineterminator="\n").writerows(rows)
    raw = buf.getvalue()
    require([tuple(r) for r in csv.reader(io.StringIO(raw), delimiter="\t")] == rows,
            "TSV round trip failed")
    return raw.encode()


def choose(name, rows, n):
    require(0 < n <= len(rows) and len({x[0] for x in rows}) == len(rows), "sample size or IDs")

    def priority(row):
        return hashlib.sha256(f"42/{name}/{row[0]}".encode()).digest()

    return sorted(rows, key=priority)[:n]


def load_qrels(root):
    labels = {}
    for path in checked(root, "qrels"):
        pairs = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            q, _, doc, rel = line.split()
            require(int(rel) > 0 and (q, doc) not in pairs, "invalid relevance record")
            pairs.add((q, doc))
        require(len({q for q, _ in pairs}) == 830, "incomplete qrels")
        labels[path.stem] = pairs
    require(len(labels["evidence"]) == 5064 and len(labels["golds"]) == 2407, "qrel counts")
    return labels


def prepare_questions(root):
    import duckdb
    iq, bq = checked(root, "infoseek", "bcp-questions")
    questions = [json.loads(line) for line in iq.read_bytes().splitlines()]
    info = [(str(i), row["question"], row["answer"]) for i, row in enumerate(questions, 1)]
    with duckdb.connect(":memory:") as db:
        pairs = db.execute("SELECT id, text FROM read_parquet(?)", [str(bq)]).fetchall()
        bcp = [(str(k), q) for k, q in pairs]
    for name, rows, count in (("infoseek", info, 300), ("bcp", bcp, 830)):
        require(len(rows) == len({r[1] for r in rows}) == count, f"duplicate/missing {name} question")
        require(all(all(v.strip() for v in r) for r in rows), f"missing {name} field")
    labels = load_qrels(root)
    for pairs in labels.values():
        require({q for q, _ in pairs} == {k for k, _ in bcp}, "question IDs differ from qrels")
    base = root / "ready"
    topics = base / "datasets" / "topics-qrels"
    info_tsv = tsv(info)
    # The upstream client uses CSV quoting, but match_eval.load_gt uses QUOTE_NONE.
    gt = csv.reader(io.StringIO(info_tsv.decode()), delimiter="\t", quoting=csv.QUOTE_NONE)
    require({r[0]: r[2] for r in gt if len(r) >= 3} == {k: a for k, _, a in info},
            "InfoSeek answers do not round trip through the scorer")
    save(base / "datasets" / "InfoSeek-Eval.tsv", info_tsv)
    save(topics / "queries.tsv", tsv(bcp))
    for which in ("golds", "evidence"):
        save(topics / f"qrel_{which}.txt", (root / f"{which}.txt").read_bytes())
    manifest = {}
    for name, rows in (("infoseek", info), ("bcp", bcp)):
        sample = choose(name, [(row[0], row[1]) for row in rows], PILOT[name])
        dest = base / "pilot" / f"{name}.tsv"
        save(dest, tsv(sample))
        manifest[name] = dict(ids=[x[0] for x in sample], population=len(rows),
                              file_sha256=digest(dest))
    emit_json(base / "pilot" / "sample.json", manifest)
    return {k: {"n": len(v["ids"]), "sha256": v["file_sha256"]} for k, v in manifest.items()}


def wiki_records(path):
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            yield row["id"], row["contents"]


def bcp_records(paths):
    import duckdb
    with duckdb.connect(":memory:") as db:
        db.execute("SET threads=1")
        for path in paths:
            cursor = db.execute("SELECT docid, text FROM read_parquet(?)", [str(path)])
            while rows := cursor.fetchmany(128):
                yield from rows


def convert(records, path, expected, *, consecutive=False, labels=None):
    """Write original text in the authors' schema. Check coverage before publishing."""
    require(not path.exists(), f"output exists: {path}")
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".jsonl.partial")
    seen = set()
    count = 0
    checksum = hashlib.sha256()
    with tmp.open("wb") as out:
        for doc, text in records:
            require(isinstance(text, str) and text.strip(), f"missing text at row {count}")
            if consecutive:
                require(type(doc) is int and doc == count, f"Wiki ID mismatch at row {count}")
            else:
                require(doc is not None and str(doc).strip() and str(doc) not in seen, f"duplicate/empty ID {doc}")
                seen.add(str(doc))
            row = json.dumps({"docid": doc, "text": text}, ensure_ascii=False, separators=(",", ":"))
            payload = (row + "\n").encode()
            out.write(payload)
            checksum.update(payload)
            count += 1
            if count % 500_000 == 0:
                print(path.name, count, flush=True)
    require(count == expected, f"expected {expected}, got {count}")
    for name, pairs in (labels or {}).items():
        require(all(doc in seen for _, doc in pairs), f"unresolved {name} documents")
    require(not path.exists(), f"output exists: {path}")
    tmp.rename(path)
    return dict(count=count, sha256=checksum.hexdigest(), bytes=path.stat().st_size,
                checked_pairs={k: len(v) for k, v in (labels or {}).items()})


def prepare_corpus(root, name):
    wiki = name == "wiki"
    paths = list(checked(root, name))
    path = root / "ready" / "data" / ("corpus.jsonl" if wiki else "browse-comp-plus-corpus.jsonl")
    receipt = path.with_suffix(".receipt.json")
    revision = SOURCES[name]["revision"]
    expected = WIKI_ROWS if wiki else BCP_ROWS
    labels = None if wiki else load_qrels(root)
    if receipt.exists() or path.exists():
        require(receipt.is_file() and path.is_file(), f"incomplete export: {path.name}")
        record = json.loads(receipt.read_bytes())
        require(record["revision"] == revision and record["count"] == expected
                and record["bytes"] == path.stat().st_size
                and record["checked_pairs"] == {k: len(v) for k, v in (labels or {}).items()}
                and digest(path) == record["sha256"], "stale corpus")
        return record
    if wiki:
        record = convert(wiki_records(paths[0]), path, WIKI_ROWS, consecutive=True)
    else:
        record = convert(bcp_records(paths), path, BCP_ROWS, labels=labels)
    record["revision"] = revision
    emit_json(receipt, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("steps", nargs="+", choices=["questions", "bcp", "wiki"])
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    for step in args.steps:
        result = prepare_questions(args.root) if step == "questions" else prepare_corpus(args.root, step)
        print(step, json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
