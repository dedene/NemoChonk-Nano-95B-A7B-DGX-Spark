#!/usr/bin/env bash
# Fetch the pinned Mistral 5 Nano checkpoint (4 consolidated safetensors shards with the MTP head, params.json,
# tekken.json) into the Hugging Face cache. hf download resumes and skips complete files, so a later start is a
# quick no-op.
set -euo pipefail

hf download "$MODEL_ID" --revision "$MODEL_REVISION"
exit 0
