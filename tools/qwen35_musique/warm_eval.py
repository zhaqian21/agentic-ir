"""Run one isolated BM25 search before the pinned MuSiQue evaluator starts its episodes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch


def invocation(task, env, log):
    """Resolve the same YAML through the pinned CLI, then run in a fresh interpreter."""
    from agent_search import cli
    calls = []

    def capture(argv, knobs):
        calls.append((list(argv), dict(knobs)))
        return 0

    with patch.object(cli, "_run_invocation", capture):
        rc = cli.main(["run", *task])
    if rc or len(calls) != 1:
        raise RuntimeError("Expected one evaluation invocation")
    argv, knobs = calls[0]
    env.update(knobs)
    env["SIGIR_PRIMING_LOG"] = str(log.resolve())
    return [sys.executable, "-B", str(Path(__file__).resolve()), "--evaluate", *argv]


def evaluate_primed(agent, evaluate, path):
    init = agent.index
    guard = threading.Lock()
    prepared = []

    def warm_index(self, units, key=None):
        if self.strategy.name != "sieve_bm25" or self.rebuild or key != "musique_structured":
            raise RuntimeError("Warm-up requires the fixed MuSiQue SIEVE-BM25 index")
        with guard:
            ref = init(self, units, key=key)
            if len(self._units) != 16583:
                raise RuntimeError("Unexpected corpus size")
            # This toolbox has its own empty state. No model request or episode is created.
            box = self.toolbox("index warmup")
            if box.state.last_hits or box.state.surfaced:
                raise RuntimeError("Warm-up state is not empty")
            start = time.monotonic()
            text = box.run("search_s", {"query": "music", "k": 2})
            if not text.startswith("search:") or not box.state.last_hits:
                raise RuntimeError("Lucene warm-up failed")
            row = dict(
                corpus=key, strategy=self.strategy.name, pid=os.getpid(),
                n=len(box.state.last_hits), sha256=hashlib.sha256(text.encode()).hexdigest(),
                action="search_s", seconds=time.monotonic() - start, timestamp=time.time(),
            )
            with path.open("a", encoding="utf8") as out:
                out.write(json.dumps(row, sort_keys=True) + "\n")
            prepared.append(row)
            print("Isolated search completed before evaluation", row, flush=True)
            return ref

    with patch.object(agent, "index", warm_index):
        evaluate()
    if not prepared:
        raise RuntimeError("The evaluator did not open an index")


def main():
    if sys.argv[1:2] == ["--evaluate"]:
        del sys.argv[1]  # Only pass the original evaluation arguments to run_eval.
        from agent_search.evaluation.run_eval import main as evaluate
        from agent_search.evaluation.agent_runner import ConditionAgent

        evaluate_primed(ConditionAgent, evaluate, Path(os.environ["SIGIR_PRIMING_LOG"]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True, help="Separate warm-up JSONL file")
    parser.add_argument("config", help="Path to the upstream MuSiQue experiment YAML")
    parser.add_argument("overrides", nargs="*", help="Pinned CLI section.key=value overrides")
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    cmd = invocation([args.config, *args.overrides], env, args.log)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
