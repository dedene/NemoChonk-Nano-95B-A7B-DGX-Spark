#!/usr/bin/env python3
"""Patch Mistral's NemoChonk vLLM fork so it serves Nano on a DGX Spark (GB10, sm_121), and so spark-bench-kit
requests are not refused. Every edit replaces one exact string and fails the build if that string is not there once.

  python3 sm121.py <site-packages>/vllm

1. sparse_mqa.py: the SPARSE_MQA backend only admits SM90/SM100. Its Triton kernels (the path SM90 takes) are
   architecture-generic, so admit SM12x too.
2. mxfp4_routed_experts.py: routed experts go to FlashInfer CuTe-DSL W4A8 on everything but SM90, and those kernels
   are SM100-only. Send SM12x down the SM90 branch (vLLM's generic MXFP4 MoE method).
3. moe.py: that branch forces the Humming backend on SM90 because only Humming runs the clamped squared-ReLU
   activation. Humming builds for SM75 and newer, so force it on SM12x as well.
4. tokenizers/mistral.py: Mistral tokenizers answer HTTP 400 to any chat_template_kwargs, and spark-bench-kit sends
   chat_template_kwargs.enable_thinking on every request. Drop the kwargs instead (thinking is set by
   reasoning_effort here). DEFAULT_REASONING_EFFORT, when set, fills in a request's missing reasoning_effort;
   unset leaves the tokenizer default ("high" in tekken.json).

Speed, output-preserving, both from tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark (Apache-2.0), each behind an env
switch so the speed sweep can turn it off:
5. mlp.py + fused_humming_moe.py: the routed experts' clamped squared-ReLU between the two Humming GEMMs runs in a
   Triton kernel (bit-exact with Humming's process_input per tonyd2wild) instead of Humming's input processing
   (~2.35 ms/token). VLLM_ML5_FAST_MOE_ACT=0 turns it off.
6. sparse_mqa.py: the sparse-MQA metadata builder declares in-place draft-decode updates, so the MTP draft steps
   stay inside one CUDA graph instead of an eager metadata rebuild per step. Decode metadata reads persistent device
   tensors, so the update is a no-op. Drafts are verified by the target model either way, so a mistake here can only
   lower the acceptance rate, not change the output. VLLM_ML5_FUSED_MTP_GRAPH=0 turns it off.
7. gdp.py: FlashInfer's CAKE Gated DeltaProduct kernel (the GDP decode/verify recurrence) refuses SM12x, so every
   GDP layer falls back to FLA's recurrent kernel, which expands the 3 Householder updates per token into separate
   steps and writes the FP32 state after each, and `gdn_decode_prep` (keyed on CAKE's windows) never runs. The same
   fork ships an NVRTC drop-in for that kernel, models/nemotron_shortcut/nvidia/gdp_recur.py (same arguments, same
   FP32 state, IEEE gates instead of CAKE's fast-math); on SM12x it stands in for CAKE. Idea from a second-opinion
   review (Gemini). VLLM_ML5_GDP_RECUR=0 turns it off.
8. eagle/config.py + logits_processor.py: let the MTP drafter use its own FP8 copy of the lm_head
   (`draft_lm_head_quantization`, already in vLLM). The 262144 x 3072 BF16 head is read once per draft token, 3 times
   per step at MTP 3. The target keeps its BF16 head with FP32 logits, and drafts are verified against it, so the
   output distribution is unchanged; only the acceptance rate can move. vLLM refuses it when head_dtype (FP32 here)
   differs from the model dtype: allowed when VLLM_SPARK_DRAFT_HEAD_QUANT=1 (serve.sh sets it with DRAFT_HEAD=fp8),
   and a quantized head then computes in the model dtype and upcasts its logits.
9. tokenizers/mistral.py: mistral-common refuses (HTTP 400) an assistant turn with neither content nor tool calls.
   Clients send exactly that when a reply was all reasoning (spark-bench-kit's agent loop, at its token cap). Such a
   turn gets a single space as content instead. Requests that were accepted before are unchanged.
"""
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
ML5 = "models/mistral/mistral_large5/nvidia"

# Edit 5 (tonyd2wild, Apache-2.0): bit-exact Triton clamped ReLU^2 for the Humming MoE path.
MLP_KERNEL = """@triton.jit
def _clamped_relu2_bf16_exact_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = (clamp_scale * tldevice.tanh(x * inv_clamp_scale)).to(tl.bfloat16).to(tl.float32)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(tl.bfloat16), mask=mask)


def _clamped_relu2_bf16_exact_into(
    hidden_states: torch.Tensor, out: torch.Tensor, clamp_scale: float
) -> None:
    assert hidden_states.is_contiguous() and out.is_contiguous()
    num_elements = hidden_states.numel()
    if num_elements == 0:
        return
    block_size = 512
    _clamped_relu2_bf16_exact_kernel[(triton.cdiv(num_elements, block_size),)](
        hidden_states,
        out,
        num_elements,
        clamp_scale,
        1.0 / clamp_scale,
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )


"""

HUMMING_OLD = """        inputs, input_scale, input_scale_2 = self.process_input(
            "w2",
            inputs=buffers["gate_up_output"],
            quanted_input=buffers["quanted_down_input"],
            activation=activation,
            scatter_idx=scatter_idx,
        )
"""

HUMMING_NEW = """        import os  # spark: Triton clamped ReLU^2 (tonyd2wild)

        w2_cfg = self.humming_configs["w2"]
        if (
            activation == MoEActivation.CLAMPED_RELU2_NO_MUL
            and not w2_cfg.input_quant_mode.should_quantize
            and scatter_idx is None
            and getattr(self.quant_config, "w2_hadamard_block_size", None) in (None, 1)
            and self.activation_config is not None
            and self.activation_config.activation_clamped_relu2_limit is not None
            and buffers["gate_up_output"].dtype == torch.bfloat16
            and buffers["quanted_down_input"].dtype == torch.bfloat16
            and os.environ.get("VLLM_ML5_FAST_MOE_ACT", "1").lower() in ("1", "true")
        ):
            from vllm.models.mistral.mistral_large5.nvidia.mlp import (
                _clamped_relu2_bf16_exact_into,
            )

            inputs = buffers["quanted_down_input"]
            _clamped_relu2_bf16_exact_into(
                buffers["gate_up_output"],
                inputs,
                float(self.activation_config.activation_clamped_relu2_limit),
            )
            input_scale = None
            input_scale_2 = None
        else:
""" + "".join("    " + line if line.strip() else line for line in HUMMING_OLD.splitlines(True))

GDP_ANCHOR = """    _CAKE_HAS_DECAY_LOWER_BOUND = (
        "decay_lower_bound"
        in inspect.signature(cake_gated_delta_product_mtp).parameters
    )
"""

GDP_RECUR = """
# spark: CAKE refuses SM12x; the fork's NVRTC gdp_recur kernel is its drop-in (patches/sm121.py, edit 7).
if os.environ.get("VLLM_ML5_GDP_RECUR", "1").lower() in ("1", "true"):
    _spark_cap = current_platform.get_device_capability()
    if _spark_cap is not None and _spark_cap.major == 12:
        from vllm.models.nemotron_shortcut.nvidia import gdp_recur as _spark_gdp_recur

        _HAS_CAKE_GDP = True
        _CAKE_HAS_DECAY_LOWER_BOUND = False
        cake_gated_delta_product_mtp = _spark_gdp_recur.gdp_recur_mtp_cuda

        def is_cake_gdp_supported(device, num_householder, num_tokens):
            if not _spark_gdp_recur.supported(num_householder, 128, 64):
                return False
            # NVRTC modules cannot load during CUDA graph capture: build them now.
            _spark_gdp_recur.precompile(num_tokens, device)
            return True
"""

LOGITS_OLD = """        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            raise ValueError(
"""

LOGITS_NEW = """        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ) and __import__("os").environ.get("VLLM_SPARK_DRAFT_HEAD_QUANT") == "1":
            # spark: a quantized (draft) head computes in the model dtype, then upcasts.
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            ).to(self.head_dtype)
        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            raise ValueError(
"""

EDITS = [
    (f"{ML5}/sparse_mqa.py",
     "        return capability.major in (9, 10)\n",
     "        return capability.major in (9, 10, 12)  # spark: SM12x takes the Triton kernels\n"),
    (f"{ML5}/mxfp4_routed_experts.py",
     "            if current_platform.is_device_capability(90):\n                if self.packed_routed_experts:\n",
     "            if current_platform.is_device_capability(90) or current_platform.is_device_capability_family(120):\n"
     "                if self.packed_routed_experts:\n"),
    (f"{ML5}/moe.py",
     "            and current_platform.is_device_capability(90)\n        ):\n            moe_config.moe_backend = \"humming\"\n",
     "            and (current_platform.is_device_capability(90)\n"
     "                 or current_platform.is_device_capability_family(120))  # spark\n"
     "        ):\n            moe_config.moe_backend = \"humming\"\n"),
    (f"{ML5}/mlp.py",
     "class ClampedReLU2FeedForward(nn.Module):\n",
     MLP_KERNEL + "class ClampedReLU2FeedForward(nn.Module):\n"),
    ("model_executor/layers/fused_moe/experts/fused_humming_moe.py",
     HUMMING_OLD, HUMMING_NEW),
    (f"{ML5}/sparse_mqa.py",
     "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n",
     "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
     "        import os  # spark: fused MTP draft graph (tonyd2wild)\n"
     "        self.supports_draft_decode_metadata_update = self.dcp_size == 1 and os.environ.get(\n"
     "            \"VLLM_ML5_FUSED_MTP_GRAPH\", \"1\").lower() in (\"1\", \"true\")\n"),
    (f"{ML5}/sparse_mqa.py",
     "        )\n\n\nclass SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):\n",
     "        )\n\n"
     "    def update_draft_decode_metadata(self, metadata: SparseMQAMetadata) -> None:\n"
     "        \"\"\"spark: decode metadata reads GPU tensors updated in place across draft steps.\"\"\"\n"
     "        return\n\n\nclass SparseMQAImpl(AttentionImpl[SparseMQAMetadata]):\n"),
    (f"{ML5}/gdp.py",
     GDP_ANCHOR, GDP_ANCHOR + GDP_RECUR),
    ("v1/worker/gpu/spec_decode/eagle/config.py",
     "        and draft.head_dtype != draft.dtype\n    ):\n",
     "        and draft.head_dtype != draft.dtype\n"
     "        and __import__(\"os\").environ.get(\"VLLM_SPARK_DRAFT_HEAD_QUANT\") != \"1\"  # spark\n    ):\n"),
    ("model_executor/layers/logits_processor.py",
     LOGITS_OLD, LOGITS_NEW),
    ("tokenizers/mistral.py",
     "    if request.chat_template is not None or request.chat_template_kwargs is not None:\n",
     "    # spark: drop chat_template_kwargs (spark-bench-kit sends enable_thinking) instead of refusing the request.\n"
     "    request.chat_template_kwargs = None\n"
     "    import os\n"
     "    if request.reasoning_effort is None and os.environ.get(\"DEFAULT_REASONING_EFFORT\"):\n"
     "        request.reasoning_effort = os.environ[\"DEFAULT_REASONING_EFFORT\"]\n"
     "    for message in request.messages:  # spark: empty assistant turns (patches/sm121.py, edit 9)\n"
     "        if isinstance(message, dict) and message.get(\"role\") == \"assistant\" and not message.get(\"tool_calls\"):\n"
     "            content = message.get(\"content\")\n"
     "            if content is None or content == [] or (isinstance(content, str) and not content.strip()):\n"
     "                message[\"content\"] = \" \"\n"
     "    if request.chat_template is not None:\n"),
]

for rel, old, new in EDITS:
    path = root / rel
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        sys.exit(f"patch anchor found {count} times in {rel}:\n{old}")
    path.write_text(text.replace(old, new))
    print(f"patched {rel}")
