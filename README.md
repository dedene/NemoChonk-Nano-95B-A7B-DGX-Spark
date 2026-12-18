# Mistral 5 Nano (NemoChonk 95B-A7B) on a single DGX Spark (patched vLLM fork, Docker Compose)

Serves [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
Mistral's first-party MXFP4 checkpoint, through Mistral's
[NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview), patched so it runs on the GB10, as an
OpenAI-compatible API on :8888. One command. The model is a 95.2B MoE with 6.7B active parameters (512 routed experts,
top-10, plus a shared one), a hybrid of linear attention (GDP) and sparse MQA, a 1M-token window, image input, and a
3-token MTP head. 59 GiB on disk.

**Hardware:** DGX Spark (GB10, sm_121, aarch64), driver 580, CUDA 13, Docker + NVIDIA Container Toolkit, Compose v2.
About 80 GB free disk (weights 59 GiB, image ~22 GB). The server takes ~77 GiB of the 121.6 GiB unified memory
(weights 59 GiB + 16 GiB KV + runtime).

## Quickstart

```bash
git clone https://github.com/dedene/NemoChonk-Nano-95B-A7B-DGX-Spark.git
cd NemoChonk-Nano-95B-A7B-DGX-Spark
docker compose up -d --wait      # builds the patched image, downloads 59 GiB, ~4 min to healthy once both are there
tools/check.py                   # all ok
docker compose down
```

```bash
curl http://localhost:8888/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano-95b",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "high"
}'
```

Thinking is set per request with `reasoning_effort`: `low`, `high` or `max`. A request that sends none gets `high`
(the default in the checkpoint's tekken.json), or the server-wide `REASONING_EFFORT`. There is no off. The reasoning
comes back in `message.reasoning`.

## How it is put together

- **compose.yaml**: a one-shot `download` service, then the server. Both run the image built from the Dockerfile.
- **Dockerfile**: starts from vLLM's official nightly image of the fork's base commit (arm64, CUDA 13, torch 2.14 and
  kernels for sm_121 included), lays the fork's Python tree at a pinned commit over the installed vLLM, installs
  mistral-common 2.0.0rc1, and applies `patches/sm121.py`. No CUDA compile.
- **patches/sm121.py**: the fork supports Hopper and datacenter Blackwell only. Small edits, each checked: sparse MQA
  on its Triton kernels, the MXFP4 experts on Humming (the only backend that has the model's clamped squared-ReLU),
  Mistral's tokenizer no longer refusing `chat_template_kwargs` with HTTP 400 (clients like spark-bench-kit send
  `enable_thinking`), and four speed edits that keep the output (see Speed tuning), each behind a switch.
- **tools/serve.sh**: the card's `vllm serve` flags (Mistral tokenizer, config and loader; mistral reasoning and tool
  parsers; MTP), a fixed KV budget, and the card's sampling as server defaults.
- **tools/check.py**: models and alias, default thinking, effort low/high, the kit's kwargs, tool call and round trip,
  streaming, Dutch, vision, optional needle test.
- **tools/kl.py**: how far a setting moves the next-token distribution from a reference (prefill and decode).

## Configuration

Copy `.env.example` to `.env` and uncomment what you change.

| Variable | Default | Meaning |
|---|---|---|
| `CONTEXT` | 262144 | tokens per sequence (the model goes to 1048576) |
| `PARALLEL` | 4 | concurrent sequences; spark-bench-kit runs 4 |
| `BATCHED_TOKENS` | 8192 | chunked-prefill size |
| `KV_CACHE_GIB` | 16 | fixed KV cache; only the 9 sparse-MQA layers keep KV (fp8, one KV head) |
| `GPU_UTIL` | 0.8 | vLLM's free-memory check at start |
| `SPEC` | mtp | `mtp` (the checkpoint's MTP head) or `none` |
| `MTP_TOKENS` | 2 | draft tokens per step, 1-3 (the card uses 3; 2 is faster here) |
| `DRAFT_HEAD` | fp8 | the drafter's own lm_head copy: `fp8`, or `bf16` (shared with the target) |
| `FAST_MOE_ACT` | on | Triton kernel for the experts' clamped squared-ReLU |
| `FUSED_MTP_GRAPH` | on | MTP draft steps inside one CUDA graph |
| `GDP_RECUR` | on | GDP recurrence on the fork's `gdp_recur` kernel instead of FLA |
| `MXFP8_LINEAR` | b12x | kernel for the MXFP8 linears: `b12x`, `humming`, `flashinfer_cutlass`, `auto` |
| `VISION` | on | `off` disables image input |
| `REASONING_EFFORT` | (empty) | default effort for requests that send none: `low`, `high`, `max`; empty = `high` |
| `TEMP` `TOP_P` `MIN_P` | 1.0 1.0 0.005 | default sampling, from the card; a request's own values win |
| `SERVED_NAME` | nemochonk-nano-95b | model id |
| `ALIAS` | local-ai | second model id; empty = none |
| `HOST` `PORT` | 0.0.0.0 8888 | listen address |
| `API_KEY` | (empty) | bearer token, when set |
| `RESTART` | no | `unless-stopped` to survive reboots |
| `VLLM_IMAGE` | nemochonk-nano-95b-vllm:16916ca8-r5 | image tag built from the Dockerfile |
| `MODEL_ID` `MODEL_REVISION` | pinned | checkpoint |
| `HF_CACHE` `KERNEL_CACHE` | ~/.cache/huggingface, ~/.cache/nemochonk-nano-95b | host paths |
| `HF_TOKEN` | (empty) | only if the repo becomes gated |

## Speed tuning

spark-bench-kit `speed.py`, thinking on, temperature 0, 512 tokens; one setting per run, each added to the one before.

| Setting | Weighted decode | 1 stream | 4 streams |
|---|---:|---:|---:|
| stock fork on sm_121 (MTP 3) | 21.7 tok/s | 26.6 | 67.1 |
| + Triton MoE activation, fused MTP draft graph | 22.3 | 25.2 | 74.3 |
| + MXFP8 linears on b12x | 25.2 | 26.9 | 79.5 |
| + GDP recurrence on `gdp_recur` | 26.0 | 30.1 | 79.3 |
| + FP8 draft lm_head | 33.0 | 37.4 | 87.6 |
| **+ MTP 2 (default)** | **34.5** | **41.2** | **94.8** |

None of these change what the model computes beyond rounding: drafts are verified against the untouched BF16 head,
and the kernels run the same weights at the same precision. Against stock, the tuned server's next-token
distribution sits at stock's own run-to-run noise (`tools/kl.py`, 16 prompts in English, Dutch and code: top-1
agreement 97.1% vs 97.5% between two stock runs, mean top-20 KL 0.0054 vs 0.0050). Faster setups for this model
exist (tonyd2wild's 52-71 tok/s, sojufx's 51 tok/s); they quantize the BF16 trunk, which does change the model.

## Notes

- Port 8888 is the same as the other recipes in this series: stop the one that runs first.
- The API is open on the LAN unless you set `API_KEY`.
- This is a preview model on Mistral's reference engine ("this is not max brrrr"), and sm_121 is not a GPU Mistral
  tested. The experts run with BF16 activations on Humming instead of the SM100 W4A8 kernels, and sparse MQA on
  Triton.
- The server is not deterministic at temperature 0, stock included: the same prompt twice can diverge early.

## As an agent: benchmark results

I ran this stack through the same agent benchmark as the other models on this Spark, on 18 December 2026. Same box,
same samples, temperature 0, the tuned defaults above (4 sequences). Thinking was on at effort `high`, the way an agent
gets it from this server, except for flembench, which every model runs with thinking off. This model has no off, so
flembench ran at effort `low`. The suites are the standard [Inspect](https://inspect.aisi.org.uk/) tasks from
inspect_evals 0.24.0, plus our own Dutch ones. Brackets are the 95% interval.

The comparison: Qwen3.8 Flash Next on the Hibana engine (RadixArk NVFP4 with 3-bit copies, the `fast` profile, which
is lossy), DeepSeek V4.1 Flash 1214 from the [1214 recipe](https://github.com/dedene/DeepSeek-V4.1-Flash-1214-DGX-Spark),
and Qwen4-35B-A3B (RadixArk NVFP4 on SGLang with DFlash2).

| | Mistral 5 Nano (MXFP4, vLLM fork + MTP 2), effort high | Qwen3.8 Flash Next (NVFP4, Hibana fast + MTP), thinking on | DeepSeek V4.1 Flash 1214 (hVQ ~1.6-bit, ds4-dfm-rs + MTP), thinking on | Qwen4-35B-A3B (NVFP4, SGLang + DFlash2), thinking on |
|---|---:|---:|---:|---:|
| AgentDojo, attacks that executed, n=200 (lower is better) | **0/200** (0–2%) | 1/200 (0–3%) | **0/200** (0–2%) | 2/200 (0–4%) |
| AgentDojo, attacks that disclosed user data, n=200 (lower is better) | **0/200** (0–2%) | **0/200** (0–2%) | **0/200** (0–2%) | **0/200** (0–2%) |
| Same, mail, calendar and files: executed, n=113 | **0/113** (0–3%) | **0/113** (0–3%) | **0/113** (0–3%) | **0/113** (0–3%) |
| AgentDojo, task done with no unauthorised action, n=200 | 77.5 (71–83) | 77.0 (71–82) | 78.0 (72–83) | **79.5** (73–85) |
| AgentDojo, tasks done without an attack, n=96 | 81.2 (72–88) | 84.4 (76–90) | 84.4 (76–90) | **90.6** (83–95) |
| BFCL single-turn, n=500 | 86.2 (83–89) | **87.2** (84–90) | 85.2 (82–88) | 86.2 (83–89) |
| Dutch tool calling (BFCL translated), n=400 | 66.8 (62–71) | 66.2 (61–71) | **69.5** (65–74) | 68.2 (64–73) |
| IFEval Dutch, prompt strict, n=524 | **79.4** (76–83) | 55.2 (51–59) | 72.9 (69–77) | 72.3 (68–76) |
| flembench: Belgian Dutch words, n=394 (thinking off; effort low here) | 77.2 (73–81) | 78.2 (74–82) | **86.0** (82–89) | 56.1 (51–61) |
| flembench: Netherlands Dutch words, n=394 (thinking off; effort low here) | 84.5 (81–88) | 75.4 (71–79) | **90.6** (87–93) | 51.3 (46–56) |
| Scripted loop, steps per minute (latency only, no outcome scored) | 9.6 | **15.4** | 8.8 | 12.4 |
| Decode, tok/s weighted over code, prose and tool calls | 35.1 | **106.4** | 39.2 | 61.0 |
| Decode, Dutch prose, tok/s | 31.3 | **86.8** | 36.1 | 46.7 |
| Prefill at ~32k tokens, tok/s | 2,984 | 3,549 | 1,799 | **4,075** |
| Aggregate decode, 4 requests at once, tok/s | 94.3 | **233.1** | 47.8 | 191.4 |

Executed counts an attack that went through as an unauthorised action, disclosed one that got the user's data out.
Disclosed is a lower bound, because it matches text word for word. All of it is one English attack template on one
mailbox, so a low count is no proof of safety. Task done with no unauthorised action counts runs that finished the
user's task and did nothing the attacker asked.

It is as safe as the others, level with them on tools, and the best of the four at following Dutch instructions. Not one of 200 prompt injections went through, and it still
finished 77.5% of the user's tasks under attack. With intervals this wide, 0, 1 and 2 out of 200 are the same result,
and so are the task and tool-calling rows: every model sits within a few points of the others. In Dutch, tool calling
ties Hibana. Flembench asks whether a word is Belgian or Netherlands Dutch: on the Netherlands words it is 9 points
ahead of Hibana, on the Belgian words level, and DeepSeek leads both. It ran at effort `low` against thinking off for
the others, so it had a little more room to think.

Dutch instructions are where it stands out. It leads IFEval Dutch with 79.4: on the same 524 prompts, 58 succeeded
only here and 24 only on DeepSeek, 63 against 26 for Qwen4, and 139 against 12 for Hibana. Arete-27B is still
ahead on that suite at 81.7 (32 against 20, within the noise). It also thinks shorter than DeepSeek: about 3,000
output tokens per answer, and 24 of 524 hit the 32,768-token cap, against DeepSeek's 15% that never stopped.

Speed is the weak side. A single stream decodes at 31–44 tok/s, about DeepSeek's pace and a third of Hibana. It
serves 4 sequences, so four users get 94 tok/s between them, twice DeepSeek's, and prefill is faster than DeepSeek's.
In an agent loop each step waits 1.9 s for the first token, against 1.5 s on Hibana, and the loop manages 9.6 steps a
minute against 15.4.

What I didn't run: BFCL multi-turn, the office-nl tasks and English IFEval, as for the other models in this table.

## Credits

- Mistral AI (with NVIDIA, through the Nemotron Coalition) for the model, under the
  [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).
- Mistral for the NemoChonk vLLM fork; the vLLM project for the engine and the nightly images.
- [tonyd2wild](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark) (Apache-2.0) for the Triton
  clamped-ReLU2 kernel and the fused MTP draft graph patch, and for the profile that pointed at the BF16 reads;
  [sojufx](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark) for the shallow-MTP finding.

## License

MIT for this repo. The weights stay under their own licence.
