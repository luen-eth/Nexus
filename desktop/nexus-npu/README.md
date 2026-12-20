# Nexus NPU runtime

Vendored from [nexus-npu v0.1.2](https://github.com/luen-eth/nexus-npu/tree/v0.1.2) under Apache-2.0.
The local worker selects OpenVINO VLMPipeline for text-only chat when an export includes a separate per-layer embedding graph. This is required by Gemma 4 E2B.
