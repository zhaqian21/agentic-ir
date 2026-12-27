"""Integration checks with the pinned upstream loop and a local scripted generator."""
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from agent_search.agent.actions import parse_tool_call
from agent_search.agent.loop import Task, run_episode
from agent_search.agent.policies import AgentPolicy

from tools.sieve_arguments import normalize, repair_searches


def flat(query, name="search_s"):
    obj = {"name": name, "query": query, "k": 3}
    return "<tool_call>" + json.dumps(obj) + "</tool_call>"


class Script:
    tools = ("search_s",)

    def __init__(self, query, finish="stop"):
        self.reply = flat(query)
        self.last_finish_reason = finish
        self.prompts = []
        self.executed = []

    def __call__(self, messages, **kwargs):
        self.prompts.append(messages)
        return self.reply if len(self.prompts) == 1 else "<answer>done</answer>"

    def run(self, name, args):
        self.executed.append((name, args))
        return "ok" if args.get("query") else "empty query"


class Integration(unittest.TestCase):
    def test_real_parser(self):
        for name in ("search_s", "search_bqldos", "search_bqlds"):
            for text in ('"lake" AND water[title]', 'a } { "b"', "地球", "arguments"):
                raw = flat(text, name)
                self.assertEqual(parse_tool_call(raw), (name, {}))
                updated = normalize(raw, parse_tool_call, tool=name)
                self.assertEqual(parse_tool_call(updated), (name, {"query": text, "k": 3}))

    def test_two_complete_turns(self):
        for enabled in (True, False):
            script = Script("water")
            base = AgentPolicy(script, "Use a search and answer in {{step_budget}} steps.")
            task = Task("id", "question")
            changes = []
            if enabled:
                with repair_searches(base, record=changes.append) as agent:
                    result = run_episode(agent, task, script, [], max_steps=5, domain="general")
                self.assertEqual(changes[0].original, script.reply)
                self.assertEqual(changes[0].call, 1)
                self.assertEqual(changes[0].normalized, result.steps[0].raw_output)
                self.assertEqual(script.executed, [("search_s", {"query": "water", "k": 3})])
            else:
                result = run_episode(base, task, script, [], max_steps=5, domain="general")
                self.assertEqual(script.executed, [("search_s", {})])
            self.assertNotIn("propose", vars(base))
            self.assertEqual(len(changes), int(enabled))
            self.assertEqual(result.llm_calls, 2)
            self.assertEqual(result.final_answer, "done")
            self.assertEqual(result.steps[0].observation, "ok" if enabled else "empty query")
            self.assertEqual(script.prompts[1][-2]["content"], result.steps[0].raw_output)

    def test_keep_truncated_or_final_turns(self):
        for reason, history in (("length", []), ("stop", [SimpleNamespace(
                name="budget", raw_output="", observation="finish")])):
            gen = Script("rain", finish=reason)
            base = AgentPolicy(gen, "system")
            with repair_searches(base) as agent:
                self.assertEqual(agent.propose(Task("q", "weather"), history), gen.reply)

    def test_restore_after_exception(self):
        gen = Script("weather")
        base = AgentPolicy(gen, "system")
        before = base.propose
        with self.assertRaisesRegex(RuntimeError, "stop test"):
            with repair_searches(base):
                with self.assertRaises(ValueError):
                    with repair_searches(base):
                        self.fail("nested attachment")
                raise RuntimeError("stop test")
        self.assertEqual(base.propose, before)
        self.assertNotIn("propose", vars(base))
        base.propose(Task("id", "q"), [])
        with self.assertRaises(ValueError):
            with repair_searches(base):
                self.fail("reused policy")

    def test_concurrent_isolation(self):
        def one(i):
            query = "term " + str(i)
            generator = Script(query)
            base = AgentPolicy(generator, "system")
            log = []
            with repair_searches(base, record=log.append):
                fixed = base.propose(Task("q", query), [])
                self.assertEqual(base.last_raw, generator.reply)
                self.assertEqual(parse_tool_call(fixed), ("search_s", {"query": query, "k": 3}))
                self.assertEqual(len(log), 1)
                self.assertEqual(log[0].normalized, fixed)
            return log[0].original

        with ThreadPoolExecutor(max_workers=12) as pool:
            self.assertEqual(list(pool.map(one, range(36))), [flat("term " + str(i)) for i in range(36)])


if __name__ == "__main__":
    unittest.main()
