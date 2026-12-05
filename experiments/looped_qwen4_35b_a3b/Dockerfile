# vLLM's Qwen4 image plus the vllm-looped-qwen38 plugin, which adds the
# LoopedQwen4MoeForCausalLM architecture used by
# sliderforthewin/Looped-Qwen4-35B-A3B. The plugin is copied from a pinned
# commit of github.com/jasontitus/loopedqwen by build.sh and installed without
# dependencies, so nothing in the base image changes.
FROM vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
COPY vllm_looped_qwen38 /opt/vllm_looped_qwen38
RUN python3 -m pip install --no-cache-dir --no-deps /opt/vllm_looped_qwen38 \
 && python3 -c "import vllm_looped_qwen38"
