#!/usr/bin/env bash
# Build local/vllm:qwen4-looped-<plugin commit> from vLLM's qwen4 image and the
# vllm-looped-qwen38 plugin at a pinned commit.
set -euo pipefail

PLUGIN_COMMIT=${PLUGIN_COMMIT:-33bc0dacf2509f761767db10661c7701b78a5907}
TAG=${TAG:-local/vllm:qwen4-looped-${PLUGIN_COMMIT:0:8}}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

context=$(mktemp -d)
trap 'rm -rf "$context"' EXIT
git clone --quiet https://github.com/jasontitus/loopedqwen.git "$context/src"
git -C "$context/src" checkout --quiet "$PLUGIN_COMMIT"
cp -r "$context/src/vllm_looped_qwen38" "$context/vllm_looped_qwen38"
cp "$HERE/Dockerfile" "$context/Dockerfile"
docker build -t "$TAG" "$context"
echo "Built $TAG"
