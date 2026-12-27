"""Capacity scheduling for independent conversations. No prompt or response changes."""
import threading, time, contextlib, json
from pathlib import Path


class Capacity:
    def __init__(self, tokens, block=576, fraction=0.71, idle=15.0, control=None):
        self.block = block
        self.tokens = tokens
        self.limit = max(min(262144, tokens), int(tokens * fraction))
        self.overhead = 10
        self.control = Path(control) if control else None
        self.next_check = 0.0
        self.last_config = None
        self.cond = threading.Condition()
        self.live = {}  # insertion order gives older conversations first pick
        self.idle = idle

    def refresh(self, now):
        if self.control is None or now < self.next_check:
            return
        self.next_check = now + 1
        if not self.control.is_file():
            return
        try:
            data = self.control.read_text(encoding="utf8")
            if data == self.last_config:
                return
            conf = json.loads(data)
            ratio = float(conf["fraction"])
            extra = int(conf["state_blocks"])
            if not (0.28 <= ratio <= 0.98 and 5 <= extra <= 22):
                return
        except (KeyError, ValueError, TypeError, OSError):
            return
        self.limit = max(min(262144, self.tokens), int(self.tokens * ratio))
        self.overhead = extra
        for s in self.live.values():
            if s["tokens"] and not s["inflight"]:
                s["cost"] = self.cost(s["tokens"])
        self.last_config = data
        print(
            "Scheduling limit",
            self.limit,
            "tokens including",
            extra,
            "state blocks per conversation",
            flush=True,
        )
        self.cond.notify_all()

    def cost(self, tokens):
        # Eight full-attention layers share the block pool with three
        # recurrent groups and their per-turn checkpoints.
        return min(
            self.limit, ((tokens + self.block - 1) // self.block + self.overhead) * self.block
        )

    def expire(self, now):
        for k, s in tuple(self.live.items()):
            if not s["inflight"] and not s["pending"] and now - s["returned"] > self.idle:
                self.live.pop(k)

    def fits(self, key):
        # Separate the reservations from actual outstanding requests. If a newer
        # request is running while its older neighbor grows, let it drain.
        budget = self.limit
        running = 0
        slots = 0
        chosen = False
        for k, s in self.live.items():
            if s["inflight"]:
                running += s["cost"]
                slots += 1
            if s["cost"] <= budget:
                budget -= s["cost"]
                if k == key:
                    chosen = True
        return chosen and slots < 64 and running + self.live[key]["cost"] <= self.limit

    @contextlib.contextmanager
    def turn(self, key, size):
        when = time.monotonic()
        with self.cond:
            self.expire(when)
            slot = self.live.setdefault(
                key, dict(tokens=0, size=0, cost=0, pending=0, inflight=False, returned=when)
            )
            slot["pending"] += 1
            while True:
                self.refresh(time.monotonic())
                self.expire(time.monotonic())
                if not slot["inflight"]:
                    # Last measured prompt plus an estimate of the added tool result.
                    # Prefix replacement can reduce the next prompt. Correct on return.
                    n = (
                        slot["tokens"] + max(0, size - slot["size"]) // 3
                        if slot["tokens"]
                        else max(1800, size // 3)
                    )
                    slot["cost"] = self.cost(n)
                    if self.fits(key):
                        slot["pending"] -= 1
                        slot["inflight"] = True
                        break
                self.cond.wait(0.5)
            scheduled = dict(
                wait_s=round(time.monotonic() - when, 4),
                estimate=slot["cost"],
                pending=sum(x["pending"] for x in self.live.values()),
                running=sum(x["inflight"] for x in self.live.values()),
                limit=self.limit,
                state_blocks=self.overhead,
            )
        answer = {}
        try:
            yield scheduled, answer
        finally:
            with self.cond:
                slot.update(inflight=False, returned=time.monotonic(), size=size)
                if "tokens" in answer:
                    slot["tokens"] = answer["tokens"]
                    slot["cost"] = self.cost(answer["tokens"])
                if answer.get("end") and not slot["pending"]:
                    self.live.pop(key, None)
                self.cond.notify_all()
