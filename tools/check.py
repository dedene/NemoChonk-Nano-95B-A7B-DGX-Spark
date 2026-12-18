#!/usr/bin/env python3
"""Does Mistral 5 Nano (NemoChonk) on the patched vLLM fork behave? Checks the model listing (and the Hermes alias),
the default thinking and what reasoning_effort low/high does (there is no off), that spark-bench-kit's
chat_template_kwargs is accepted, the reasoning/answer split, a tool call and its round trip, streaming, Dutch and an
image against a running server, optionally plus needle-in-a-haystack retrieval at long context.

  tools/check.py                          # functional checks
  tools/check.py --needle 131072 250000   # also hide a key in N tokens of filler and ask for it back
  tools/check.py --url http://10.0.0.158:8889

Exit code 1 if anything fails. Standard library only.
"""
import argparse
import base64
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

# Every reply gets a token cap, so a reasoning loop fails a check instead of hanging it.
THINK_TOKENS = 8192
NOTEBOOK = ("A notebook costs 4 euros and a pen costs 1.50 euros. "
            "How much do 3 notebooks and 2 pens cost, in euros? Reply with the number only.")


class Server:
    def __init__(self, url: str, model: str):
        self.base, self.model = url.rstrip("/"), model

    def _open(self, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as err:
            raise RuntimeError(f"HTTP {err.code} {err.read().decode(errors='replace')[:400]}") from None
        except urllib.error.URLError as err:
            sys.exit(f"{self.base}{path}: {err.reason} (is the server up? docker compose ps)")

    def models(self) -> list[dict]:
        return json.load(self._open("/v1/models")).get("data", [])

    def ask(self, prompt: str | list, messages: list | None = None, **body) -> dict:
        """One non-streamed turn; returns the message plus usage and finish_reason."""
        body.setdefault("max_tokens", THINK_TOKENS)
        msgs = messages or [{"role": "user", "content": prompt}]
        reply = json.load(self._open("/v1/chat/completions", {"model": self.model, "messages": msgs, **body}))
        choice = reply["choices"][0]
        return {**choice["message"], "usage": reply.get("usage", {}), "finish": choice.get("finish_reason")}

    def stream(self, prompt: str, **body) -> tuple[str, str]:
        """One streamed turn; returns (reasoning, content) as they arrived in the deltas."""
        parts = {"reasoning": [], "content": []}
        body = {"model": self.model, "stream": True, "max_tokens": THINK_TOKENS,
                "messages": [{"role": "user", "content": prompt}], **body}
        for raw in self._open("/v1/chat/completions", body):
            event = raw.decode().removeprefix("data:").strip()
            if not event or event == "[DONE]":
                continue
            for choice in json.loads(event).get("choices", []):
                delta = choice.get("delta", {})
                parts["reasoning"].append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                parts["content"].append(delta.get("content") or "")
        return "".join(parts["reasoning"]), "".join(parts["content"])


def reasoning(msg: dict) -> str:
    return (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()


def clean(text: str | None) -> str:
    return (text or "").strip()


def leaked(text: str) -> bool:
    """Mistral control tokens ([THINK], [/THINK], [TOOL_CALLS], ...) in user-visible text."""
    return any(tok in text for tok in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[INST]", "</s>"))


def model_listed(srv: Server):
    names = [m.get("id", "") for m in srv.models()]
    return srv.model in names, f"ids {names}"


def alias(srv: Server):
    """Hermes on the Spark calls model id local-ai; vLLM only answers names it serves."""
    if "local-ai" not in [m.get("id") for m in srv.models()]:
        return None, "no local-ai alias (ALIAS is empty)"
    reply = Server(srv.base, "local-ai").ask("Reply with the word pong only.", temperature=0)
    return "pong" in clean(reply["content"]).lower(), f"answer {clean(reply['content'])!r}"


def default_effort(srv: Server):
    """No kwargs, as Hermes sends it: the tokenizer default (high) thinks, and the thinking lands in reasoning."""
    msg = srv.ask(NOTEBOOK, temperature=0)
    answer = clean(msg["content"])
    ok = bool(reasoning(msg)) and "15" in answer and not leaked(answer)
    return ok, f"answer {answer!r}, reasoning {len(reasoning(msg))} chars, finish {msg['finish']}"


def effort_lengths(srv: Server):
    """reasoning_effort low / high on the same prompt, temperature 0. The reasoning lengths are shown, not judged
    (max is left out: it can run past the cap)."""
    lengths, answers = {}, {}
    for level in ("low", "high"):
        msg = srv.ask(NOTEBOOK, reasoning_effort=level, temperature=0)
        lengths[level], answers[level] = len(reasoning(msg)), clean(msg["content"])
    ok = all("15" in a and not leaked(a) for a in answers.values())
    return ok, "reasoning chars " + ", ".join(f"{k} {v}" for k, v in lengths.items()) + f"; answers {answers}"


def kit_kwargs(srv: Server):
    """spark-bench-kit sends chat_template_kwargs.enable_thinking. Stock, Mistral tokenizers answer HTTP 400 to any
    chat_template_kwargs; the recipe patch drops them, so: no 400, and it still thinks."""
    msg = srv.ask("What is 17 + 25? Digits only.", chat_template_kwargs={"enable_thinking": False}, temperature=0)
    answer = clean(msg["content"])
    return "42" in answer and not leaked(answer), (f"answer {answer!r}, reasoning {len(reasoning(msg))} chars "
                                                   "(enable_thinking has no effect)")


CREATE_EVENT = {"type": "function", "function": {
    "name": "create_event",
    "description": "Create a calendar event.",
    "parameters": {"type": "object", "required": ["title", "date"], "properties": {
        "title": {"type": "string"},
        "date": {"type": "string", "description": "ISO date, YYYY-MM-DD"}}}}}
EVENT_PROMPT = "Add a calendar event titled Sprint Review on 12 March 2027."


def tool_call(srv: Server):
    msg = srv.ask(EVENT_PROMPT, tools=[CREATE_EVENT], tool_choice="auto", temperature=0)
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, f"no tool call; content {clean(msg.get('content'))[:240]!r}, finish {msg['finish']}"
    fn = calls[0].get("function", {})
    raw = fn.get("arguments", {})
    args = json.loads(raw) if isinstance(raw, str) else raw
    ok = fn.get("name") == "create_event" and args.get("date") == "2027-03-12" and "Sprint Review" in str(args.get("title"))
    return ok, f"{fn.get('name')}({json.dumps(args, ensure_ascii=False)})"


def tool_round_trip(srv: Server):
    """The call comes back the way OpenAI clients send history: arguments as a JSON string, an id from another
    server (Mistral wants 9-character ids; vLLM truncates them)."""
    messages = [
        {"role": "user", "content": EVENT_PROMPT},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "create_event", "arguments": json.dumps({"title": "Sprint Review", "date": "2027-03-12"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"status": "created", "id": "EV-4471"})},
    ]
    msg = srv.ask("", messages=messages, tools=[CREATE_EVENT], tool_choice="auto", temperature=0)
    answer, calls = clean(msg.get("content")), msg.get("tool_calls") or []
    return "EV-4471" in answer and not calls and not leaked(answer), f"answer {answer[:120]!r}, calls {len(calls)}"


def streaming(srv: Server):
    think, answer = srv.stream("What is the capital of Belgium? One word.", temperature=0)
    text = clean(answer)
    ok = "Brussels" in text and not leaked(text + think)
    return ok, f"reasoning {len(think)} chars, answer {text[:70]!r}"


def dutch(srv: Server):
    """Shown, not judged: Dutch is one of the card's ~50 languages."""
    msg = srv.ask("Wat is de hoofdstad van West-Vlaanderen? Antwoord in één Nederlandse zin.", temperature=0)
    answer = clean(msg["content"])
    return not leaked(answer) and bool(answer), f"answer {answer[:120]!r}"


def stripes_png(colours: list[tuple[int, int, int]], width: int = 96, height: int = 64) -> bytes:
    """A PNG of vertical stripes, one per colour, left to right."""
    row = b"\0" + b"".join(bytes(colours[x * len(colours) // width]) for x in range(width))
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * height)) + chunk(b"IEND", b""))


def vision(srv: Server):
    """Three stripes in an order a text-only guess would not produce."""
    png = stripes_png([(0, 0, 255), (255, 220, 0), (255, 0, 0)], width=192, height=128)
    try:
        msg = srv.ask([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}},
                       {"type": "text", "text": "Name the colours of the three vertical stripes, left to right. "
                                                "Comma-separated colour names only."}],
                      reasoning_effort="low", temperature=0)
    except RuntimeError as err:
        if "image" in str(err).lower() and "limit" in str(err).lower():
            return None, "images off (VISION=off)"
        raise
    answer = clean(msg["content"])
    found = [answer.lower().find(word) for word in ("blue", "yellow", "red")]
    return -1 not in found and found == sorted(found), f"answer {answer!r}"


def bench_ready(srv: Server):
    """vLLM has no /slots; show the window the bench will see."""
    entry = next((m for m in srv.models() if m.get("id") == srv.model), {})
    return True, f"max_model_len {entry.get('max_model_len')}; slots = PARALLEL (spark-bench-kit wants 4)"


def needle(srv: Server, tokens: int):
    """Hide a key among ~`tokens` tokens of synthetic service logs, at a random depth, and ask for it."""
    rng = random.Random(tokens)
    key = f"{rng.randrange(10**7, 10**8)}"
    lines = [f"2026-10-16T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
             f"worker-{rng.randrange(64):02} {rng.choice(('GET', 'POST', 'PUT'))} /api/v2/"
             f"{rng.choice(('orders', 'users', 'stock', 'invoices'))}/{rng.randrange(10**6)} -> "
             f"{rng.choice((200, 200, 200, 201, 404, 503))} in {rng.randrange(2, 900)} ms"
             for _ in range(tokens // 40)]
    depth = rng.uniform(0.1, 0.9)
    lines.insert(int(len(lines) * depth), f"NOTICE maintenance key for tonight is {key}")
    start = time.time()
    msg = srv.ask("\n".join(lines) + "\n\nWhat is tonight's maintenance key? Reply with the key only.",
                  reasoning_effort="low", temperature=0)
    got, n = clean(msg["content"]), msg["usage"].get("prompt_tokens", 0)
    return key in got, f"{n:,} tokens, depth {depth:.0%}, {time.time() - start:.0f} s: expected {key}, got {got!r}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("NEMOCHONK_URL", "http://127.0.0.1:8888"))
    ap.add_argument("--model", default=os.environ.get("NEMOCHONK_MODEL", "nemochonk-nano-95b"))
    ap.add_argument("--needle", type=int, nargs="*", default=[], metavar="TOKENS")
    args = ap.parse_args()

    srv = Server(args.url, args.model)
    checks = [(fn.__name__.replace("_", " "), fn) for fn in
              (model_listed, alias, default_effort, effort_lengths, kit_kwargs, tool_call, tool_round_trip, streaming,
               dutch, vision, bench_ready)]
    checks += [(f"needle {n:,}", lambda s, n=n: needle(s, n)) for n in args.needle]
    failures = 0
    for name, check in checks:
        try:
            ok, detail = check(srv)
        except RuntimeError as err:   # an HTTP error fails this check, not the whole run
            ok, detail = False, str(err)
        failures += ok is False
        print(f"{'skip' if ok is None else 'ok  ' if ok else 'FAIL'}  {name:20} {detail}", flush=True)
    sys.exit(failures > 0)


if __name__ == "__main__":
    main()
