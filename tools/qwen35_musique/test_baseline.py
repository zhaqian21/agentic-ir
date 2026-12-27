"""All tests use synthetic model replies and local files only."""
from __future__ import annotations

import collections
import concurrent.futures
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from admission import Capacity
import audit
import cohort
import relay

MODEL = "Qwen/Qwen3.5-4B"
FAKE_Q = "musique_structured__2hop__10_20"


class CohortTests(unittest.TestCase):
    def test_partitions(self):
        ids = list(cohort.PILOT) + [f"musique_structured__2hop__{i}" for i in range(100)]
        for args in (dict(parts=1), dict(parts=4), dict(tail=19)):
            plan = cohort.partition(ids, **args)
            self.assertEqual(plan["smoke"], list(cohort.PILOT))
            self.assertCountEqual(ids, [key for group in plan.values() for key in group])
        self.assertEqual(cohort.partition(ids, tail=19)["secondary"], ids[-19:])
        with self.assertRaises(ValueError):
            cohort.partition(ids + [ids[-1]])
        with self.assertRaises(ValueError):
            cohort.partition(ids, parts=2, tail=10)

    def test_paired(self):
        ids = Path(cohort.__file__).with_name("paired.ids").read_text().splitlines()
        selected = cohort.paired(ids)["paired"]
        self.assertEqual(collections.Counter(map(cohort.hop, selected)), {2: 34, 3: 33, 4: 33})
        with self.assertRaises(ValueError):
            cohort.paired(ids[1:])

    def test_normalization(self):
        self.assertEqual(audit.score("The city!", "City"), (1, 1.0))
        self.assertEqual(audit.score("The", "a"), (0, 0.0))
        self.assertEqual(audit.score("no", "no way"), (0, 0.0))
        self.assertEqual(audit.score("x x", "x y"), (0, 0.5))


class SchedulingTests(unittest.TestCase):
    def test_no_overbooking(self):
        gate = Capacity(1102696, idle=0.2)

        def exercise(index):
            for j in range(9):
                tokens = min(261000, 20_000 + index * 350 + 20_000 * j)
                with gate.turn(str(index), tokens * 3) as (schedule, done):
                    with gate.cond:
                        used = sum(v["cost"] for v in gate.live.values() if v["inflight"])
                        self.assertLessEqual(used, gate.limit)
                    self.assertLessEqual(schedule["running"], 64)
                    done.update(tokens=tokens, end=j == 8)
                    time.sleep(0.001)
            return 9

        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            self.assertEqual(sum(pool.map(exercise, range(80))), 720)
        self.assertFalse(gate.live)

    def test_limits_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = Path(tmp) / "resident.json"
            ctrl.write_text('{"fraction":0.75, "state_blocks":10}')
            gate = Capacity(1102696, control=ctrl)
            with self.assertRaises(RuntimeError):
                with gate.turn("sample", 4000):
                    raise RuntimeError("fixture")
            ctrl.write_text('{"fraction":')
            gate.next_check = 0
            with gate.turn("sample", 3_000_000) as (schedule, done):
                self.assertEqual(schedule["estimate"], int(0.75 * 1102696))
                done.update(tokens=262140, end=True)
            self.assertFalse(gate.live)


class AuditTests(unittest.TestCase):
    def test_wrong_precision(self):
        cfg = dict(
            model=MODEL, revision=audit.MODELS[MODEL], argv=relay.server_args(MODEL, 8100, 0.98)
        )
        audit.check_server(cfg, MODEL)
        cfg["argv"][cfg["argv"].index("--dtype") + 1] = "float16"
        with self.assertRaises(ValueError):
            audit.check_server(cfg, MODEL)

    def test_corrupted_labels(self):
        row = dict(
            instance_id=FAKE_Q,
            question="q",
            gold_answer="correct",
            final_answer="correct",
            answer_em=1,
            answer_f1=1,
            cached_input_tokens=10,
            prompt_tokens=20,
            completion_tokens=5,
            reasoning_tokens=0,
            llm_calls=1,
            stopped="answer",
            trajectory=[
                dict(action="search_s", args={}, hit_ids=["doc"], read_ids=[], observation="hit")
            ],
            tool_errors=0,
        )
        row["recall@10"] = 1
        row.update(gold_ids=["doc"], retrieved=[dict(doc_id="doc")])
        truth = dict(text="q", answer="correct", supports={"doc"})
        self.assertEqual(audit.validate_row(row, truth)["net"], 15)
        with self.assertRaises(ValueError):
            audit.validate_row(dict(row, answer_em=0), truth)
        with self.assertRaisesRegex(ValueError, "recall"):
            audit.validate_row(dict(row, retrieved=[]), truth)
        with self.assertRaisesRegex(ValueError, "support"):
            audit.validate_row(dict(row, gold_ids=["other"]), truth)

    def test_repeated_actions(self):
        a = dict(
            action="search_s", args={"query": "x"}, hit_ids=["x"], read_ids=[], observation="hit"
        )
        b = dict(action="fetch_s", args={"rank": 1}, hit_ids=[], read_ids=["x"], observation="text")
        c = dict(a, args={"query": "y"})
        self.assertEqual(audit.repeats([a, b] * 3), 3)
        self.assertEqual(audit.repeats([a, b, c] * 2), 1)
        self.assertEqual(audit.repeats([a, a, a, a]), 3)
        self.assertEqual(audit.repeats([a, dict(a, observation="new evidence")]), 0)
        self.assertEqual(audit.repeats([b, dict(action="none"), b]), 0)

    def test_ledger(self):
        usage = dict(
            prompt_tokens=50, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=30)
        )
        receipts = [
            dict(id=i, mock=False, model=MODEL, phase=phase, usage=usage)
            for i, phase in enumerate(("agent", "prefill", "fallback"))
        ]
        row = dict(prompt=150, output=6, cached=90, calls=1)
        phases = audit.check_receipts([row], receipts, MODEL, set())
        self.assertEqual(sum(phases.values()), 3)
        with self.assertRaises(ValueError):
            audit.check_receipts([row], receipts + receipts[:1], MODEL, set())
        with self.assertRaises(ValueError):
            audit.check_receipts([row], receipts[:-1], MODEL, set())

    def test_cancelling_ledger_errors(self):
        truth = {"a": {"text": "text A"}, "b": {"text": "text B"}}
        rows, entries = [], []
        for qid, value in (("a", 13), ("b", 29)):
            rows.append(dict(instance_id=qid, calls=1, prompt=value, output=2, cached=0))
            tag = audit.question_key(truth[qid]["text"], "1970-01-01")
            entries.append(
                dict(
                    id=qid,
                    model=MODEL,
                    mock=False,
                    question=tag,
                    started=1,
                    phase="agent",
                    usage=dict(prompt_tokens=value, completion_tokens=2),
                )
            )
        audit.check_receipts(rows, entries, MODEL, set(), truth)
        entries[0]["usage"], entries[1]["usage"] = entries[1]["usage"], entries[0]["usage"]
        with self.assertRaisesRegex(ValueError, "match the question"):
            audit.check_receipts(rows, entries, MODEL, set(), truth)

    def test_forced_answer_requests(self):
        budget = {"role": "user", "content": "STEP BUDGET REACHED. Tools are now DISABLED."}
        messages = [{"role": "system", "content": "test"}, {"role": "user", "content": "q"}, budget]
        base = dict(model=MODEL, seed=42, temperature=0.6)
        pre = dict(
            base,
            messages=messages + [{"role": "assistant", "content": "<answer>"}],
            continue_final_message=True,
            add_generation_prompt=False,
            max_tokens=2000,
            stop=["</answer>"],
        )
        fallback = dict(
            base,
            messages=messages + [{"role": "user", "content": "You did NOT provide <answer> tags."}],
            max_tokens=512,
        )
        self.assertEqual(relay.phase(pre, MODEL), "prefill")
        self.assertEqual(relay.phase(fallback, MODEL), "fallback")
        for invalid in (
            dict(pre, stop=[]),
            dict(pre, temperature=0.7),
            dict(fallback, max_tokens=2000),
            dict(fallback, top_p=0.95),
        ):
            with self.assertRaises(ValueError):
                relay.phase(invalid, MODEL)

    def test_request_roundtrip(self):
        request = dict(
            model=MODEL,
            temperature=0.7,
            top_p=0.95,
            seed=42,
            presence_penalty=1.1,
            max_tokens=4000,
            chat_template_kwargs=dict(enable_thinking=False),
            messages=[dict(role="system", content="test"), dict(role="user", content="task")],
        )
        reply = dict(
            model=MODEL,
            usage=dict(prompt_tokens=18, completion_tokens=2),
            choices=[dict(message=dict(content="<answer>demo"))],
        )
        client = relay.local
        payload = relay.wire(request)
        with tempfile.TemporaryDirectory() as tmp, relay.Relay(
            Path(tmp), MODEL, 8111, 0, Capacity(1102696)
        ) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            path = "/v1/chat/completions"
            try:
                with mock.patch.object(
                    relay, "local", return_value=(200, relay.wire(reply))
                ) as call:
                    code, body = client(server.server_port, path, payload)
                    self.assertEqual((code, json.loads(body)), (200, reply))
                    call.assert_called_once_with(8111, path, payload)
                    wrong = dict(request, seed=17)
                    self.assertEqual(client(server.server_port, path, relay.wire(wrong))[0], 400)
                    self.assertEqual(call.call_count, 1)
            finally:
                server.shutdown()
                worker.join(3)
            entries = list(audit.records(server.receipts))
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["input"], relay.digest(payload))
            self.assertNotIn("messages", entries[0])


if __name__ == "__main__":
    unittest.main()
