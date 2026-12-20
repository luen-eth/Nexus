# Windows validation for v0.3.0-beta.1

Tests ran on Windows 11 Pro x64, Intel Core Ultra 5 245KF, Intel AI Boost with driver 32.0.100.5600, approximately 32 GB of RAM and GeForce RTX 5070 with 12 GB of VRAM. The inference package uses OpenVINO 2026.5.1. These are observations from one system. Graph support depends on the export, driver and hardware.

## Models and results

| Task | Exact export | Result |
| --- | --- | --- |
| Chat | [LFM2.5 1.2B INT4 GQ](https://huggingface.co/OpenVINO/LFM2.5-1.2B-Instruct-int4-gq-ov/tree/dd87f45890fa1a06efae5c69a6770deb5749ec5a) | NPU pipeline returned 4 for 2+2. Chat and generate requests shared a session. |
| Embedding | [BGE base English INT8](https://huggingface.co/OpenVINO/bge-base-en-v1.5-int8-ov/tree/9a76c2f2cf23bb2fd4a20469a5170cb7ebe0d5d2) | Auto selected NPU. Two strings produced different 768-element vectors. |
| Transcription | [Whisper Base FP16](https://huggingface.co/OpenVINO/whisper-base-fp16-ov/tree/84fbe975a79a8c996fd32c036558f29e2db6670f) | NPU pipeline transcribed the JFK sample including “country”. |
| Object detection | [YOLOv8n ONNX](https://huggingface.co/webml/yolov8n/tree/85bc8d7ab30d4065a41909d756c42819b67b4388/onnx) | NPU and Hybrid returned bus and person boxes. OpenVINO assigned the whole graph to NPU in Hybrid. |
| Native GGUF | [SmolLM2 135M Instruct Q8_0](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) | CPU and CUDA completed the France capital prompt with Paris. Explicit NPU rejected GGUF and left the embedding session usable. |
| Speech synthesis | [SpeechT5](https://huggingface.co/llmware/speech-t5-tts-ov/tree/b5b56bd191c5d386c8369a6c94078cd950df9057) | CPU produced a PCM WAV. This NPU driver rejected compilation. |
| Visual chat | [Qwen3 VL 2B INT4](https://huggingface.co/OpenVINO/Qwen3-VL-2B-Instruct-int4-ov/tree/f7fb2837b4729a3d322bf33eb285872511d6cd08) | CPU identified a bus. Explicit NPU compilation failed after several minutes. |
| Image generation | [Stable Diffusion 1.5 INT8](https://huggingface.co/OpenVINO/stable-diffusion-v1-5-int8-ov/tree/cb4df51ea6b332962d8df636d6a4e0209c2f51e9) | CPU and the CPU/NPU/CPU pipeline produced 512 × 512 PNG data. Decoding with the OpenVINO GPU plugin failed on this NVIDIA card, so the hybrid path uses CPU decoding. |
| Raw tensors | [ViT Tiny INT8](https://huggingface.co/OpenVINO/vit_tiny_cls-int8-ov/tree/f7c879b2a409d45951ae37f8425a22bdfefb6eb6) | The core worker returned output tensors on CPU and NPU for a zero input. NPU required a fixed batch of one. Classification accuracy was not evaluated. |

The chat and embedding rows refer to GenAI pipeline targets. The runtime graph rows use execution device properties. A successful format check does not measure model quality. The model downloads are governed by their own licenses.

## Observations

- With three resident models, the dashboard captured approximately 21.5 tokens/s for a 45-token NPU chat response and 480 ms for a separate embedding request. The NPU counter showed about 1.9 GB of shared memory. The measurements include concurrent activity and are examples, not throughput guarantees.
- The standalone worker reported about 188 MB allocated for the BGE session and about 1.77 GB during LFM generation in separate samples. The device property can include other work. A YOLO request completed in about 78 ms. An experimental hybrid image run took approximately 72 seconds to load and 39 seconds to generate. First-compile times vary.
- Manual unload returned 409 on subsequent inference and preserved the other model. The five-minute timer changed a BGE slot to Sleeping. The next embedding request loaded it again. Offline unit tests cover disabled, 5, 15 and 30 minute retention and a pending request.
- Windows performance counters showed GPU engine, neural engine, VRAM and shared NPU memory activity. Native dashboard, model list, chat and server screens were rendered at 1110 × 780 during testing.
- A fresh data directory, a system-only PATH, an unavailable external interpreter and disconnected HTTP proxy endpoints were used to test first extraction and local embedding inference. The packaged backend loaded BGE on the NPU. After dropping a streaming client, three follow-up requests completed and the queue reached two waiting requests. Three subsequent BGE unload and load cycles each reported 211,431,424 allocated bytes in this run.
- The Python OpenAI and Ollama clients exercised the local server. Docker Desktop with LAN disabled reached the Windows API through host.docker.internal. A temporary Open WebUI container listed the NPU model and completed a conversation.
- The TLS listener was tested on a second loopback port with automatic and supplied PEM files. Wrong keys and plaintext on the TLS port were rejected. User keys failed admin operations. A separate physical client, firewall traversal, a fresh OS installation and a physically disconnected network were not tested.

## Reproduce the checks

Run `cargo test --release --locked --workspace --features cuda` for the workspace and `cargo test --release --locked --features cuda --bin nexus hub_download -- --ignored` to exercise the public Hub. The upstream tokenizer parity tests require separate reference data.

Use the [nexus-npu fixtures](https://github.com/luen-eth/nexus-npu/tree/v0.1.2#hardware-verification), including bus.jpg and jfk.wav, in a local fixture directory. Save the Q8_0 file as `SmolLM2.gguf`. Keep the export directory names from the table. For extended checks include SpeechT5, Qwen3 VL and Stable Diffusion. In a test environment with `openai`, `ollama` and `requests` installed, run the following command from the repository root.

```powershell
python packaging/windows/verify.py .\nexus.exe C:\Fixtures --docker --idle --extended
```

The harness uses a fresh temporary data directory, random keys and loopback listeners. Docker, the five-minute wait and the three larger CPU pipeline checks can be omitted independently. The CUDA and Intel NPU fixtures require the corresponding devices. Ordinary desktop users do not need this harness.
