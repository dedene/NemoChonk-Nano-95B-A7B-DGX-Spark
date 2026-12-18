# Mistral's NemoChonk vLLM fork for the GB10 (sm_121). The fork's install docs build vLLM against its upstream base
# commit (VLLM_USE_PRECOMPILED at 5443de9e). This starts from vLLM's own nightly image of that same commit (arm64,
# CUDA 13, torch and kernels for sm_121 included), lays the fork's Python tree over the installed package, installs
# the fork's pinned Python deps, and applies patches/sm121.py. No CUDA compile: the SM100-only FlashMLA sparse-MQA
# kernels a source build adds are not used on sm_121.
FROM vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2@sha256:dcf6956985060928409ca5a818d8de1a0e40a3c907231ed7ebab1806f15e31e2

ARG FORK_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
ARG FORK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3

# The image has no git.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/fork
RUN git init -q . \
    && git remote add origin "$FORK_REPO" \
    && git fetch -q --depth 1 origin "$FORK_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "$FORK_COMMIT"

# Python sources only: the compiled extensions stay those of the base image, built from the same base commit.
# `python3 -P` everywhere below: from /opt/fork, a plain `import vllm` finds the checkout instead of the installed one.
RUN site="$(python3 -P -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && test "$site" != /opt/fork \
    && tar -C /opt/fork --exclude='*.so' --exclude='__pycache__' -cf - vllm | tar -C "$site" -xf - \
    && cmp /opt/fork/vllm/transformers_utils/configs/mistral.py "$site/vllm/transformers_utils/configs/mistral.py"

# The base image carries the fork's torch 2.14.0, FlashInfer 0.7.6.post1 and humming-kernels 0.1.20, but
# mistral-common 1.13.1; the fork needs 2.0 for tekken.json v15 (reasoning effort settings).
RUN uv pip install --system --break-system-packages --no-cache "mistral_common[image]==2.0.0rc1"

COPY patches/sm121.py /opt/sm121.py
RUN python3 /opt/sm121.py "$(python3 -P -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')"

# Import the model, the patched modules and the tokenizer; no GPU at build time, so nothing runs a kernel.
WORKDIR /
RUN python3 -P -c "import vllm, vllm.models.mistral.mistral_large5.nvidia.model, vllm.tokenizers.mistral, humming, mistral_common; print('ok', vllm.__file__, mistral_common.__version__)"
