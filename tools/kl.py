#!/usr/bin/env python3
"""How far does a server setting move the model's next-token distribution? Teacher-forced comparison against a
reference: the same token sequences are scored by each setting (prompt_logprobs, top 20), and the script reports
top-1 agreement and the KL divergence over the top-20 tokens, renormalized (a proxy, not full-vocabulary KL).

  tools/kl.py gen   runs/kl-ref.json                 # on the reference server: greedy replies -> token sequences
  tools/kl.py score runs/kl-ref.json runs/kl-a.json  # on any server: top-20 logprobs at every reply position
  tools/kl.py cmp   runs/kl-a.json runs/kl-b.json    # top-1 agreement, mean / p99 KL (a = reference)
  tools/kl.py dec   runs/dec-a.json                  # greedy decode with top-20 logprobs (the decode kernels)
  tools/kl.py dcmp  runs/dec-a.json runs/dec-b.json  # same metrics over the positions before the replies diverge

Score the reference twice to see the noise floor. Run `score` with SPEC=none: speculative decoding does not take
part in prompt scoring, and some engines refuse prompt_logprobs with it. Standard library only.
"""
import argparse
import json
import math
import sys
import urllib.request

PROMPTS = [
    "Explain in four sentences why the sky is blue.",
    "Write a Python function that merges two sorted lists, with a docstring and two doctests.",
    "Vat in drie zinnen samen waarom fietsen in Vlaanderen zo populair is.",
    "List five practical tips for telling a client that a project will be two weeks late.",
    "A train leaves Ghent at 14:05 and reaches Liège at 16:50. How long is the trip? Show the steps.",
    "Vertaal naar het Engels: 'Gelieve het getekende contract voor vrijdag terug te sturen.'",
    "What is the difference between a process and a thread?",
    "Write a SQL query for the ten customers with the highest total order amount in 2026.",
    "Return a JSON object with name, city and age for a fictional person from Bruges. JSON only.",
    "Schrijf een korte, beleefde e-mail om een vergadering van maandag te verplaatsen naar woensdag.",
    "Why does ice float on water? Mention hydrogen bonds.",
    "Write a bash one-liner that counts the lines of every .py file under the current directory.",
    "Wat is het verschil tussen een btw-nummer en een ondernemingsnummer in België?",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    "Explain what a Kalman filter does to a software developer, without equations.",
    "Geef drie tips om een vergadering efficiënter te maken, als genummerde lijst.",
]


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def gen(args) -> None:
    seqs = []
    for prompt in PROMPTS:
        messages = [{"role": "user", "content": prompt}]
        ids = post(args.url, "/tokenize", {"model": args.model, "messages": messages})["tokens"]
        reply = post(args.url, "/v1/chat/completions", {
            "model": args.model, "messages": messages, "temperature": 0, "max_tokens": args.tokens,
            "reasoning_effort": args.effort, "return_token_ids": True})
        out = reply["choices"][0].get("token_ids")
        if not out:
            sys.exit("the server returned no token_ids (return_token_ids unsupported?)")
        seqs.append({"prompt_len": len(ids), "ids": ids + out})
    json.dump({"model": args.model, "seqs": seqs}, open(args.out, "w"))
    print(f"{len(seqs)} sequences, {sum(len(s['ids']) - s['prompt_len'] for s in seqs)} scored positions -> {args.out}")


def score(args) -> None:
    ref = json.load(open(args.ref))
    scored = []
    for seq in ref["seqs"]:
        reply = post(args.url, "/v1/completions", {
            "model": args.model, "prompt": seq["ids"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 20})
        plp = reply["choices"][0].get("prompt_logprobs") or reply.get("prompt_logprobs")
        positions = []
        for pos in range(seq["prompt_len"], len(seq["ids"])):
            entry = plp[pos] or {}
            positions.append({str(k): (v["logprob"] if isinstance(v, dict) else v) for k, v in entry.items()})
        scored.append(positions)
    json.dump({"scored": scored}, open(args.out, "w"))
    print(f"scored {sum(map(len, scored))} positions -> {args.out}")


def dec(args) -> None:
    """Prompt scoring is a prefill; some kernels only run in decode. Record greedy replies with top-20 logprobs."""
    seqs = []
    for prompt in PROMPTS:
        reply = post(args.url, "/v1/chat/completions", {
            "model": args.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": args.tokens, "reasoning_effort": args.effort, "logprobs": True, "top_logprobs": 20})
        content = (reply["choices"][0].get("logprobs") or {}).get("content") or []
        seqs.append([{"token": c["token"], "top": {t["token"]: t["logprob"] for t in c["top_logprobs"]}}
                     for c in content])
    json.dump({"decoded": seqs}, open(args.out, "w"))
    print(f"{len(seqs)} replies, {sum(map(len, seqs))} positions with logprobs -> {args.out}")


def dcmp(args) -> None:
    a, b = json.load(open(args.a))["decoded"], json.load(open(args.b))["decoded"]
    kls, agree, n, prefix = [], 0, 0, []
    for sa, sb in zip(a, b):
        k = 0
        for pa, pb in zip(sa, sb):
            n += 1
            agree += max(pa["top"], key=pa["top"].get) == max(pb["top"], key=pb["top"].get)
            kls.append(kl_top(pa["top"], pb["top"]))
            k += 1
            if pa["token"] != pb["token"]:
                break
        prefix.append(k)
    kls.sort()
    print(f"positions {n} (shared prefix per reply: {prefix})  top-1 agreement {agree / n:.4f}  "
          f"mean KL {sum(kls) / n:.5f}  p99 KL {kls[int(0.99 * (n - 1))]:.4f}  max KL {kls[-1]:.3f}")


def kl_top(p: dict, q: dict) -> float:
    """KL(p || q) over p's top tokens, both renormalized; a token q lacks gets q's lowest probability."""
    pz = math.log(sum(math.exp(v) for v in p.values()))
    qz = math.log(sum(math.exp(v) for v in q.values()))
    floor = min(q.values())
    return max(0.0, sum(math.exp(lp - pz) * ((lp - pz) - (q.get(t, floor) - qz)) for t, lp in p.items()))


def cmp(args) -> None:
    a, b = json.load(open(args.a))["scored"], json.load(open(args.b))["scored"]
    kls, agree, n = [], 0, 0
    for sa, sb in zip(a, b):
        for p, q in zip(sa, sb):
            if not p or not q:
                continue
            n += 1
            agree += max(p, key=p.get) == max(q, key=q.get)
            kls.append(kl_top(p, q))
    kls.sort()
    print(f"positions {n}  top-1 agreement {agree / n:.4f}  mean KL {sum(kls) / n:.5f}  "
          f"p99 KL {kls[int(0.99 * (n - 1))]:.4f}  max KL {kls[-1]:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name, fn in (("gen", gen), ("score", score), ("dec", dec)):
        sp = sub.add_parser(name)
        if name == "score":
            sp.add_argument("ref")
        sp.add_argument("out")
        sp.add_argument("--url", default="http://127.0.0.1:8888")
        sp.add_argument("--model", default="nemochonk-nano-95b")
        sp.add_argument("--tokens", type=int, default=256)
        sp.add_argument("--effort", default="low")
        sp.set_defaults(fn=fn)
    for name, fn in (("cmp", cmp), ("dcmp", dcmp)):
        sp = sub.add_parser(name)
        sp.add_argument("a")
        sp.add_argument("b")
        sp.set_defaults(fn=fn)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
