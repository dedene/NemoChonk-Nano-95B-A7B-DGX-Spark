#!/usr/bin/env bash
# Start Mistral's NemoChonk vLLM fork for Mistral 5 Nano on a DGX Spark: the card's flags (Mistral tokenizer, config
# and loader, mistral reasoning and tool parsers, 3-token MTP) plus a fixed KV budget, so it starts the same whatever
# else runs on the box. Extra arguments are passed on to `vllm serve`.
set -euo pipefail

snapshot="/root/.cache/huggingface/hub/models--${MODEL_ID//\//--}/snapshots/${MODEL_REVISION}"
[[ -f $snapshot/params.json ]] || { echo "checkpoint missing at ${snapshot}" >&2; exit 3; }

for knob in CONTEXT PARALLEL BATCHED_TOKENS KV_CACHE_GIB; do
  [[ ${!knob} =~ ^[0-9]+$ ]] || { echo "${knob} must be a whole number (got ${!knob})" >&2; exit 2; }
done
[[ $GPU_UTIL =~ ^0\.[0-9]+$ ]] || { echo "GPU_UTIL must be a fraction like 0.8 (got ${GPU_UTIL})" >&2; exit 2; }
for knob in TEMP TOP_P MIN_P; do
  [[ ${!knob} =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "${knob} must be a number (got ${!knob})" >&2; exit 2; }
done

[[ $MTP_TOKENS =~ ^[1-3]$ ]] || { echo "MTP_TOKENS must be 1, 2 or 3 (got ${MTP_TOKENS})" >&2; exit 2; }
# The drafter's own lm_head copy: bf16 (shared with the target) or fp8 (patches/sm121.py, edit 8).
head_opt=""
case $DRAFT_HEAD in
  bf16) ;;
  fp8) head_opt=',"draft_lm_head_quantization":"fp8"'; export VLLM_SPARK_DRAFT_HEAD_QUANT=1 ;;
  *) echo "DRAFT_HEAD must be bf16 or fp8 (got ${DRAFT_HEAD})" >&2; exit 2 ;;
esac
draft=()
case $SPEC in
  mtp) draft=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}${head_opt}}") ;;
  none) ;;
  *) echo "SPEC must be mtp or none (got ${SPEC})" >&2; exit 2 ;;
esac

mm=()
case $VISION in
  on) ;;
  off) mm=(--limit-mm-per-prompt '{"image":0}') ;;
  *) echo "VISION must be on or off (got ${VISION})" >&2; exit 2 ;;
esac

# Thinking is reasoning_effort low/high/max; there is no off. Empty leaves the tokenizer default, high. The patched
# fork reads DEFAULT_REASONING_EFFORT for requests that send none (patches/sm121.py).
case ${REASONING_EFFORT:-} in
  ''|low|high|max) export DEFAULT_REASONING_EFFORT=${REASONING_EFFORT:-} ;;
  *) echo "REASONING_EFFORT must be low, high, max or empty (got ${REASONING_EFFORT})" >&2; exit 2 ;;
esac

# Output-preserving speed patches (patches/sm121.py, edits 5-7), read by the patched fork.
for knob in FAST_MOE_ACT FUSED_MTP_GRAPH GDP_RECUR; do
  case ${!knob} in on|off) ;; *) echo "${knob} must be on or off (got ${!knob})" >&2; exit 2 ;; esac
done
VLLM_ML5_FAST_MOE_ACT=0
VLLM_ML5_FUSED_MTP_GRAPH=0
VLLM_ML5_GDP_RECUR=0
[[ $FAST_MOE_ACT == on ]] && VLLM_ML5_FAST_MOE_ACT=1
[[ $FUSED_MTP_GRAPH == on ]] && VLLM_ML5_FUSED_MTP_GRAPH=1
[[ $GDP_RECUR == on ]] && VLLM_ML5_GDP_RECUR=1
export VLLM_ML5_FAST_MOE_ACT VLLM_ML5_FUSED_MTP_GRAPH VLLM_ML5_GDP_RECUR

# Kernel for the checkpoint's MXFP8 linears (same weights and precision, another GEMM). auto = vLLM's order
# (FlashInfer CUTLASS on sm_121).
kernels=()
case $MXFP8_LINEAR in
  auto) ;;
  b12x|humming|flashinfer_cutlass) kernels=(--kernel-config "{\"linear_backend_per_quant\": {\"mxfp8\": \"${MXFP8_LINEAR}\"}}") ;;
  *) echo "MXFP8_LINEAR must be auto, b12x, humming or flashinfer_cutlass (got ${MXFP8_LINEAR})" >&2; exit 2 ;;
esac

names=("$SERVED_NAME")
[[ -n ${ALIAS:-} ]] && names+=("$ALIAS")
auth=()
[[ -n ${API_KEY:-} ]] && auth=(--api-key "$API_KEY")

echo "nemochonk-nano-95b mxfp4/mxfp8 spec=${SPEC}x${MTP_TOKENS} fast_moe_act=${FAST_MOE_ACT} fused_mtp_graph=${FUSED_MTP_GRAPH} gdp_recur=${GDP_RECUR} draft_head=${DRAFT_HEAD} mxfp8_linear=${MXFP8_LINEAR} vision=${VISION} seqs=${PARALLEL} batched=${BATCHED_TOKENS}" \
     "kv=${KV_CACHE_GIB}GiB gmu=${GPU_UTIL} context=${CONTEXT} effort=${REASONING_EFFORT:-tokenizer default high}" \
     "sampling temp=${TEMP} top_p=${TOP_P} min_p=${MIN_P}"

exec vllm serve "$snapshot" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --served-model-name "${names[@]}" \
  --host "$HOST" --port "$PORT" \
  --max-model-len "$CONTEXT" \
  --max-num-seqs "$PARALLEL" \
  --max-num-batched-tokens "$BATCHED_TOKENS" \
  --kv-cache-memory-bytes "$((KV_CACHE_GIB * 1024 * 1024 * 1024))" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --override-generation-config "{\"temperature\": ${TEMP}, \"top_p\": ${TOP_P}, \"min_p\": ${MIN_P}}" \
  "${draft[@]}" \
  "${kernels[@]}" \
  "${mm[@]}" \
  --reasoning-parser mistral \
  --enable-auto-tool-choice \
  --tool-call-parser mistral \
  "${auth[@]}" \
  "$@"
