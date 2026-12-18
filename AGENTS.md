# AGENTS.md

Serve Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview: 95.2B total / 6.7B active MoE, first-party MXFP4 routed experts
+ MXFP8 trunk, 59 GiB) on one DGX Spark with Mistral's vLLM fork, patched for sm_121, via Docker Compose.

## Layout

- `compose.yaml`: `download` (one-shot `hf download` into the host HF cache) -> `nemochonk` (vLLM on :8888). Both use
  the image built from `Dockerfile`; the `x-image` anchor holds `image:` and `build:`.
- `Dockerfile`: vLLM's nightly image of the fork's base commit, the fork's Python tree laid over the installed package,
  mistral-common 2.0.0rc1, then `patches/sm121.py`. Bump the `-rN` tag in compose.yaml and .env.example with every
  change to either file, or `up` keeps the old build.
- `patches/sm121.py`: exact-string edits (1-4 to run on sm_121 and with the kit, 5-8 for speed, each behind a
  switch), each must match once or the build fails.
- `tools/serve.sh`: every engine flag; validates settings (exit 2), checks the snapshot (exit 3).
- `tools/check.py`: functional checks, stdlib only. `tools/kl.py`: next-token KL vs a reference setting.
  `tools/download.sh`: pinned download.
- Knobs are `${VAR:-default}` in compose.yaml, read by serve.sh; `.env.example` documents them.

## Spark

`ssh zenjoy@10.0.0.158`, repo at `~/Development/NemoChonk-Nano-95B-A7B-DGX-Spark`, weights in
`~/.cache/huggingface`, kernel caches in `~/.cache/nemochonk-nano-95b`. GB10, sm_121, 128 GB unified, driver 580,
CUDA 13, Compose v5. :8888 is the daily model for Hermes (Hibana); put it back after a bring-up.

## Verify

```bash
docker compose config --quiet
shellcheck tools/*.sh
python3 -m py_compile tools/*.py patches/*.py
docker compose up -d --wait      # on the Spark; ~4 min warm, the first build pulls ~20 GB
tools/check.py                   # all ok
```

## Pins

- Base image: `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2`, index digest
  `sha256:dcf6956985060928409ca5a818d8de1a0e40a3c907231ed7ebab1806f15e31e2` (arm64 manifest
  `sha256:c5386f49ce892849d0e8eaa1012017c65476279c924b1aa81bc1b2faf9e8a58a`). Python 3.14, torch 2.14.0+cu132,
  FlashInfer 0.7.6.post1 (sm121a JIT cache included), humming-kernels 0.1.20, triton 3.8.0.
- Fork: `mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3` (base commit 5443de9e, the one
  its install docs pin for `VLLM_USE_PRECOMPILED`).
- mistral-common 2.0.0rc1 (the image has 1.13.1; tekken.json v15 needs 2.0).
- Weights: `mistralai/NemoChonk-Nano-95B-A7B-Preview@734979ee6f2e51b194a223139ce58b00f7a6dde2`.

## Model facts

- Mistral format only: `consolidated-*.safetensors`, `params.json`, `tekken.json`; serve with `--tokenizer-mode
  mistral --config-format mistral --load-format mistral`. Architecture `MistralLarge5ForCausalLM` in the fork: 72
  sublayers, GDP linear attention (3 Householder steps per token) + 9 sparse-MQA layers (DSA top-2048, one KV head, fp8 KV),
  512 routed experts top-10 + 1 shared on a 768-d latent, clamped squared-ReLU, 3-token MTP head in the checkpoint,
  Pixtral vision encoder.
- Thinking: `reasoning_effort` low / high / max; tekken.json declares default `high` when a request sends none (the
  fork's README says low; the tokenizer settings win). No off. `[THINK]...[/THINK]` goes to `message.reasoning` with
  `--reasoning-parser mistral`.
- Card sampling: temperature 1.0, top_p 1.0, min_p 0.005 (lower top_p "increases the chance of endless
  generations"). serve.sh sets these as server defaults via `--override-generation-config`.
- Licence: Mistral 5 Ecosystem Open-Weight License (modified MIT; a separate licence for model-as-a-service or
  companies above $1B revenue; internal evaluation exempt).

## Findings (2026-12-18, bring-up)

- The fork supports SM90 and SM100 only. On sm_121 three code paths refuse or pick SM100-only kernels; all have a
  generic alternative in the same tree, so the patch only re-routes:
  1. `SPARSE_MQA.supports_compute_capability` admits major 9/10. Its Triton kernels (the SM90 path) run on SM12x.
  2. Routed experts on anything but SM90 go to FlashInfer CuTe-DSL W4A8 (SM100). SM12x now takes the SM90 branch:
     vLLM's generic `Mxfp4MoEMethod` on the packed checkpoint.
  3. That branch forces the Humming backend on SM90 because only Humming runs `CLAMPED_RELU2_NO_MUL` (b12x and Marlin
     don't). Humming builds for SM75+, so it is forced on SM12x too. The log shows `HummingIndexedExperts
     [w=float4e2m1, a=none]`: MXFP4 weights, BF16 activations (the SM100 path is W4A8 with MXFP8 activations).
  GDP falls back to FLA on its own (cuDNN "Frost" prefill is SM100-only).
- Mistral tokenizers answer HTTP 400 to any `chat_template_kwargs` (`validate_request_params`), and spark-bench-kit
  sends `chat_template_kwargs.enable_thinking` on every request. Patch 4 drops them, and fills a missing
  `reasoning_effort` from `DEFAULT_REASONING_EFFORT` (serve.sh's `REASONING_EFFORT`).
- Build trap: in a `RUN` with `WORKDIR /opt/fork`, `python3 -c 'import vllm'` imports the checkout (cwd is on
  sys.path), so the overlay and the patches landed on the checkout itself and the server ran stock code ("Mistral
  DSA requires MLA + MoE"). Every lookup uses `python3 -P` now, and the build `cmp`s one overlaid file.
- Cold start ~4 min: load 59.09 GiB in 64 s, warmup + CUDA graphs 89 s. `MISTRAL_SPARSE_MQA cannot update draft decode
  metadata in place` is logged with MTP on: it rebuilds attention metadata eagerly (a speed cost, not an error).
- check.py all ok on 2026-12-18: effort high by default, enable_thinking accepted, tool call + round trip, streaming,
  Dutch ("Brugge"), vision.

## Findings (2026-12-18, speed tuning)

Kit `speed.py`, thinking on (effort high), temperature 0, 512 tokens, 4 slots; one setting per chain config
(`tune-nemochonk-*`). Every setting kept is output-preserving: drafts are verified against the BF16 target head, and
the kernel swaps change rounding only.

| Setting (cumulative unless noted) | Weighted decode | 1 stream | 4 streams | Prefill 8K |
|---|---:|---:|---:|---:|
| stock (MTP 3) | 21.7 | 26.6 | 67.1 | 2462 |
| + Triton clamped-ReLU2 (edit 5) | 21.9 | 26.8 | 72.2 | 2476 |
| + fused MTP draft graph (edit 6) | 22.3 | 25.2 | 74.3 | 2471 |
| + MXFP8 linears on b12x | 25.2 | 26.9 | 79.5 | 2695 |
| (same, MXFP8 on Humming instead) | 25.3 | 29.3 | 77.0 | 2680 |
| + gdp_recur GDP kernel (edit 7) | 26.0 | 30.1 | 79.3 | 2714 |
| + FP8 draft lm_head (edit 8) | 33.0 | 37.4 | 87.6 | 2746 |
| **+ MTP 2 (default)** | **34.5** | **41.2** | **94.8** | 2726 |
| (same, MTP 1) | 34.0 | 36.0 | 96.2 | 2747 |

- The FP8 draft head is the big one: the 262144 x 3072 BF16 head (1.6 GB) was read once per draft token.
- Fewer draft tokens help on GB10, as sojufx found: each draft token wakes up to 10 more experts per MoE layer.
- Quality check (`tools/kl.py`, 16 prompts EN/NL/code, SPEC=none, top-20 renormalized KL, a proxy): the tuned kernels
  vs stock sit at stock's own run-to-run noise. Prefill (3284 positions): top-1 0.9708 / mean KL 0.0054 vs stock
  repeat 0.9747 / 0.0050. Decode (shared prefixes, ~925 positions): 0.9839 / 0.0040 vs stock repeat 0.9848 /
  0.0031. Stock itself is not deterministic at temperature 0 (12/12 greedy replies diverged between two runs).
- Ideas and two of the patches came from tonyd2wild's recipe (edits 5, 6) and from second opinions by GPT-6.3 Astra
  and Gemini 4 Neon (MXFP8 on b12x, FP8 draft head, gdp_recur). Not tried, because they change the model: a quantized
  trunk (tonyd2wild B: MXFP8, KL 0.010, 52 tok/s; E32: INT4, KL 0.028, 71.5 tok/s, on his prompts).
- Neon flagged a possible stale slot in `KimiK3IndexerMetadataBuilder.update_draft_decode_metadata` with the fused
  draft graph (draft steps 1-2 write step 0's indexer slot). It can only cost acceptance, not output; acceptance
  stayed at 2.4-2.8 of 3. Not fixed.

## Constraints

- Not a stock engine: the fork is Mistral's reference implementation ("this is not max brrrr"), and SM12x is not a
  path Mistral tested. Re-check the patches against every new fork commit.
- Never `hf cache prune` on the Spark. Write our own scripts.
