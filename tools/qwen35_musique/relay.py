"""Local-only vLLM launcher and usage logger for the pinned SIEVE evaluator."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import http.server
import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path

from admission import Capacity
from audit import MODELS, check_server, expect

LOOPBACK = "127.0.0.1"
WINDOW = 262144


def server_args(model, port, memory):
    expect(0 < memory < 1, "Invalid memory target")
    ref = MODELS[model]
    return [
        "vllm",
        "serve",
        model,
        "--revision",
        ref,
        "--tokenizer-revision",
        ref,
        "--host",
        LOOPBACK,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "auto",
        "--max-model-len",
        str(WINDOW),
        "--language-model-only",
        "--max-num-seqs",
        "64",
        "--max-num-batched-tokens",
        "16384",
        "--gpu-memory-utilization",
        str(memory),
        "--enable-prefix-caching",
        "--reasoning-parser",
        "qwen3",
        "--enable-prompt-tokens-details",
        "--generation-config",
        "vllm",
        "--seed",
        "42",
        "--default-chat-template-kwargs",
        '{"enable_thinking":false}',
    ]


def wire(msg):
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode()


def digest(body):
    return hashlib.sha256(body).hexdigest()


def phase(req, model):
    expect(req["model"] == model and not req.get("stream"), "Wrong model or streaming")
    expect(req["seed"] == 42 and 0 < req["max_tokens"] <= 4000, "Unexpected generation settings")
    msgs = req["messages"]
    expect(msgs[0]["role"] == "system" and msgs[1]["role"] == "user", "Message roles")
    expect(
        all(
            m["role"] in {"system", "assistant", "user"} and isinstance(m["content"], str)
            for m in msgs
        ),
        "Non-text message",
    )
    common = {"model", "messages", "max_tokens", "temperature", "seed", "stop", "stream"}
    if "chat_template_kwargs" in req:
        expect(
            set(req) <= common | {"chat_template_kwargs", "presence_penalty", "top_p"},
            "Unexpected agent parameters",
        )
        expect(req["chat_template_kwargs"]["enable_thinking"] is False, "Thinking enabled")
        expect(req["temperature"] == 0.7 and req["top_p"] == 0.95, "Sampling")
        expect(req["presence_penalty"] == 1.1, "Penalty")
        return "agent"
    expect(
        req["temperature"] == 0.6
        and "STEP BUDGET REACHED. Tools are now DISABLED." in msgs[-2]["content"],
        "Unrecognized post-budget request",
    )
    if req.get("continue_final_message") is True:
        expect(
            req["max_tokens"] == 2000 and req["add_generation_prompt"] is False,
            "Prefill configuration",
        )
        expect(msgs[-1] == {"role": "assistant", "content": "<answer>"}, "Prefill")
        expect(
            req.get("stop") == ["</answer>"]
            and set(req) <= common | {"add_generation_prompt", "continue_final_message"},
            "Unexpected prefill parameters",
        )
        return "prefill"
    expect(
        req["max_tokens"] == 512 and "You did NOT provide <answer> tags." in msgs[-1]["content"],
        "Answer fallback",
    )
    expect(set(req) <= common and msgs[-1]["role"] == "user", "Unexpected fallback parameters")
    return "fallback"


def local(port, path, body=None):
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=580 if body else 15)
    try:
        conn.request("POST" if body else "GET", path, body, {"Content-Type": "application/json"})
        result = conn.getresponse()
        return result.status, result.read()
    finally:
        conn.close()


def probe(port, model):
    status, body = local(port, "/v1/models")
    expect(
        status == 200
        and any(
            m["id"] == model and m["max_model_len"] == WINDOW for m in json.loads(body)["data"]
        ),
        "Wrong server",
    )
    status, stats = local(port, "/metrics")
    config = next(s for s in stats.decode().splitlines() if s.startswith("vllm:cache_config_info{"))
    fields = dict(re.findall(r'(\w+)="([^"]+)"', config))
    expect(status == 200 and fields.get("enable_prefix_caching") == "True", "Cache disabled")
    expect(fields.get("cache_dtype") in {"auto", "bfloat16"}, "Wrong cache dtype")
    capacity = int(fields["kv_cache_size_tokens"])
    expect(capacity >= WINDOW, "Native window does not fit")
    return capacity, int(fields["block_size"])


class Relay(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, directory, model, port, listen, capacity):
        self.model = model
        self.port = port
        self.receipts = directory / "receipts.jsonl"
        self.write_lock = threading.Lock()
        self.capacity = capacity
        super().__init__((LOOPBACK, listen), Handler)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.reply(*local(self.server.port, self.path))

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        start = time.time()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            expect(0 < size <= 8 * 1024 * 1024, "Unexpected request size")
            request = self.rfile.read(size)
            payload = json.loads(request)
            kind = phase(payload, self.server.model)
            question = digest(payload["messages"][1]["content"].encode())
        except (KeyError, ValueError, IndexError, TypeError, AttributeError):
            self.send_error(400, "Invalid evaluation request")
            return
        try:
            with self.server.capacity.turn(question, size) as (schedule, done):
                code, raw = local(self.server.port, self.path, request)
                if code != 200:
                    self.reply(code, raw)
                    return
                result = json.loads(raw)
                usage = result["usage"]
                expect(result["model"] == self.server.model, "Unexpected response model")
                text = result["choices"][0]["message"].get("content") or ""
                done.update(
                    tokens=usage["prompt_tokens"],
                    end=kind == "fallback" or "<answer>" in text or "</answer>" in text,
                )
            record = dict(
                id=uuid.uuid4().hex,
                model=self.server.model,
                phase=kind,
                mock=False,
                started=start,
                elapsed=time.time() - start,
                question=question,
                usage=usage,
                input=digest(request),
                response=digest(raw),
                scheduler=schedule,
            )
            with self.server.write_lock, self.server.receipts.open("ab") as fp:
                fp.write(wire(record) + b"\n")
        except (http.client.HTTPException, OSError, ValueError, KeyError, IndexError, TypeError):
            self.send_error(502, "No verifiable model response")
            return
        self.reply(200, raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("serve", "relay"))
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--listen", type=int, default=8101)
    parser.add_argument("--memory", type=float, default=0.98)
    opts = parser.parse_args()
    expect(
        1024 <= opts.port <= 65535 and 1024 <= opts.listen <= 65535 and opts.port != opts.listen,
        "Choose distinct unprivileged ports",
    )
    args = server_args(opts.model, opts.port, opts.memory)
    record = dict(model=opts.model, revision=MODELS[opts.model], argv=args)
    destination = opts.directory / "local-server.json"
    if opts.action == "serve":
        opts.directory.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            expect(json.loads(destination.read_bytes()) == record, "Use a new stage directory")
        else:
            with destination.open("xb") as f:
                f.write(wire(record) + b"\n")
        env = dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
        subprocess.run(args, check=True, env=env)
        return
    server = json.loads(destination.read_bytes())
    check_server(server, opts.model)
    expect(server == record, "Mismatched launch parameters")
    capacity, block = probe(opts.port, opts.model)
    window = Capacity(capacity, block, control=opts.directory / "resident.json")
    with Relay(opts.directory, opts.model, opts.port, opts.listen, window) as httpd:
        print("Local measurement port", httpd.server_port, "KV capacity", capacity, flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
