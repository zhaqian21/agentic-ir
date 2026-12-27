import unittest
from dataclasses import replace
from .blind import independent, MAX_OUTPUT
from .context import Passage
from .offline import Receipt, replay_until_stop, request_digest, rerank, route
from .review import Decision
from .stream import Chain, Turn


class Replay(unittest.TestCase):
    def test_exact_request_only(self):
        docs = [Passage("x", "fetch", "The plane flew across the ridge.")]
        question = "When did the plane land?"
        _, messages = independent(question, docs)
        first = Receipt("model", request_digest("model", messages, MAX_OUTPUT), '{"status":"open"}', "stop")
        choice, used = rerank(question, "May", docs, (), "model", first, self.fail)
        self.assertTrue(used)
        self.assertEqual(choice.answer, "May")
        for broken in (None, replace(first, model="other"), replace(first, digest="different")):
            with self.assertRaises(ValueError):
                rerank(question, "May", docs, (), "model", broken, self.fail)
        with self.assertRaises(ValueError):
            rerank(question+"!", "May", docs, (), "model", first, self.fail)

    def test_no_lookahead_or_cherry_picking(self):
        def events():
            yield Turn("search_s", 1400, 0, 5, spans=(Passage("a","snippet","Lava maker."),))
            self.fail("Future request accessed")
        stop = replay_until_stop(Chain("Who?", 2048), events())
        self.assertEqual(route(stop, self.fail), (None, stop.messages))
        self.assertEqual(route(replace(stop, messages=()), self.fail), ("", ()))
        self.assertEqual(route(None, lambda: Decision("old", "pending_check", ticket=("new",))),
                         (None, ("new",)))
        self.assertEqual(route(None, lambda: Decision("", "missing")), ("", ()))
