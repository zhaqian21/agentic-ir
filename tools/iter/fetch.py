"""Pin, resume and verify the public ITER inputs. No model calls or index builds."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "repro479" / "iter100"
SOURCES = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
OUTPUT = threading.Lock()


def report(*args):
    with OUTPUT:
        print(time.strftime("%H:%M:%S"), *args, flush=True)


def targets(root, groups):
    for group in groups:
        source = SOURCES[group]
        prefix = "" if group == "encoder" else "datasets/"
        for key, spec in source["files"].items():
            location = {"infoseek": "infoseek.jsonl",
                        "bcp-questions": "bcp-queries.parquet"}.get(group, f"{group}/{key}")
            if group == "qrels":
                location = "golds.txt" if key.endswith("golds.txt") else "evidence.txt"
            path = root / location
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("invalid target")
            route = f"{prefix}{source['repo']}/resolve/{source['revision']}/{key}"
            if group == "qrels":
                route = f"https://raw.githubusercontent.com/{source['repo']}/{source['revision']}/{key}"
            yield path, spec, route


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"unexpected size: {path.name}")
    if "sha256" in spec:
        with path.open("rb") as handle:
            matched = hashlib.file_digest(handle, "sha256").hexdigest() == spec["sha256"]
    else:
        header = f"blob {spec['bytes']}\0".encode("ascii")
        matched = hashlib.sha1(header + path.read_bytes()).hexdigest() == spec["git_blob"]
    if not matched:
        raise ValueError(f"digest mismatch: {path.name}")


def retrieve(item, base, fetch):
    path, spec, route = item
    if path.exists() or not fetch:
        verify(path, spec)
        report("verified", path.name, spec["bytes"])
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    url = route if route.startswith("https://raw.githubusercontent.com/") else f"{base}/{route}"
    tmp = path.with_name(path.name + ".part")
    for attempt in range(10):
        size = tmp.stat().st_size if tmp.exists() else 0
        if size >= spec["bytes"]:
            break
        report("transfer", path.name, size, "/", spec["bytes"])
        result = subprocess.run([
            "curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "20", "--max-time", "7200", "--speed-limit", "1024",
            "--speed-time", "75", "-C", "-", "-o", str(tmp), url,
        ])
        if result.returncode == 0 and tmp.stat().st_size == spec["bytes"]:
            break
        time.sleep(min(90, 4 * (attempt + 1)))
    verify(tmp, spec)
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)
    report("verified", path.name, spec["bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--fetch", action="store_true", help="Download missing inputs only")
    parser.add_argument("--groups", choices=list(SOURCES), nargs="+", default=list(SOURCES))
    parser.add_argument("--base", default="https://huggingface.co",
                        choices=["https://huggingface.co", "https://hf-mirror.com"])
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    queue = list(targets(options.root, dict.fromkeys(options.groups)))
    queue.sort(key=lambda item: -item[1]["bytes"])
    if options.fetch:
        options.root.mkdir(exist_ok=True, parents=True)
        needed = sum(max(0, spec["bytes"] - sum(f.stat().st_size for f in
                     (path, path.with_name(path.name + ".part")) if f.exists()))
                     for path, spec, _ in queue)
        if shutil.disk_usage(options.root).free < needed:
            raise SystemExit(f"Insufficient disk space for {needed} bytes")
    with concurrent.futures.ThreadPoolExecutor(options.workers) as pool:
        futures = [pool.submit(retrieve, item, options.base, options.fetch) for item in queue]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    print("complete", len(queue), "files", sum(item[1]["bytes"] for item in queue), "bytes")


if __name__ == "__main__":
    main()
