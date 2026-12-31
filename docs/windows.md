# Nexus for Windows

[Download the Windows x64 beta](https://github.com/luen-eth/Nexus/releases/tag/v0.3.0-beta.16) · [Hardware results](windows-validation.md) · [Rust NPU library](https://github.com/luen-eth/nexus-npu)

![Nexus beta.14 dashboard with example NPU and CUDA activity](assets/windows-dashboard.png)

*The dashboard preview uses simulated readings. See [hardware results](windows-validation.md) for measurements.*

## Updates

Open **Updates** to check GitHub manually or enable daily checks. Save any work before starting an update. Nexus verifies the download, applies the update and restarts automatically.

The startup check for NPU drivers runs independently. Select **View updates** on the notification to compare the versions, then **Open optional updates** to review the driver in Windows Settings. Windows handles driver installation. You can also run **Check driver** manually.

## Start here

1. Use Windows 11 x64 with current graphics drivers. For NPU workloads, install the Intel AI Boost driver from your device vendor. The NVIDIA path needs a compatible NVIDIA driver. CPU mode works without either accelerator.
2. Verify the supplied SHA-256 and run `Nexus-<version>-Windows-x64-WebSetup.exe`. Allow 4 GB of temporary space. During setup, the wizard downloads verified OpenVINO packages from PyPI and llama.cpp from GitHub. A working NVIDIA device selects the CUDA build (about 780 MB total). Other systems use the CPU build (about 142 MB total). Updates reuse files that match the bundled SHA-256 manifest. If a download fails, check the connection and click Retry. The existing installation stays in place during download. The optional offline build is named `Nexus-<version>-Windows-x64-Setup.exe`. Select the installation folder and optional desktop shortcut. Launch Nexus from Start. The installer places the engine and OpenVINO runtime under the application folder. Windows Settings can uninstall the application without deleting your model library. The older beta.1 uses the portable layout and unpacks on first use. Both layouts keep user data in `%LOCALAPPDATA%\Nexus` by default.
3. Open **Models**. Start with BGE for a small embedding test or LFM2.5 for chat. Choose **View files**, review the license and download a ready package. New registrations are limited to the catalog. Existing library entries are preserved.
4. Choose a unique ID, task, backend and idle time. Save the model and press **Load**. The first compilation can take several minutes. Use **Try** to run a loaded model. Image generation, speech, detection, embeddings and tensor results can be saved to a file. For text chat, select a model in **Chat**, send a message and use **Stop** to cancel decoding.
5. **Unload** frees one model and preserves the files. Other models stay available. To change settings unload the model and choose **Edit**. Automatic unloading can be disabled or set to 5, 15 or 30 minutes. A sleeping model wakes on the next request. A manually unloaded model needs an explicit load.

Search is limited to the bundled catalog. The downloader pins each approved revision, checks sizes and advertised LFS SHA-256 digests and stages downloads before installation. Only load trusted models. Review the model card before downloading. A file extension or catalog entry alone cannot guarantee that a graph will compile on your driver. Check the task before saving. Raw checkpoint repositories can require separate conversion. This application does not run remote repository code or convert models.

## Execution and metrics

The Windows installation contains the Rust engine, egui UI and server, plus a private CPython runtime with OpenVINO, GenAI, tokenizers and their dependencies. Each OpenVINO session owns a private worker process managed by [nexus-npu 0.1.2](https://github.com/luen-eth/nexus-npu/releases/tag/v0.1.2). Native GGUF runs inside Rust. No Python installation or developer tools are needed for the release. Use `NEXUS_HOME` to override the writable data directory. Model registrations are stored in `models.json`. Use a single application instance per data directory when editing the registry.

| Selection | Behavior |
| --- | --- |
| Auto | GGUF uses CPU. For OpenVINO chat, embeddings, transcription and graphs, consider device availability and model size against reported memory. Try NPU first when suitable and retry a failed load on CPU. Speech synthesis, image generation and visual chat default to CPU. |
| NPU | Request Intel NPU explicitly. An unsupported export fails to load. No automatic CPU retry. |
| Hybrid | Use OpenVINO HETERO for IR and ONNX. The whole graph can land on one device. Image pipelines use CPU text encoding, NPU denoising and CPU decoding. |
| CPU | Run supported GGUF or OpenVINO models on the CPU. |
| CUDA | Use the native NVIDIA path for supported GGUF language models. |

Click CPU, GPU, NPU, RAM, VRAM or Shared to inspect the last minute. Windows performance counters supply the busiest engine, largest dedicated adapter allocation and shared memory associated with the neural engine. The Nexus process figure excludes worker processes. Missing counters are unavailable. Shared memory is part of system RAM. The OpenVINO allocation sample in metrics is device telemetry and must not be summed across models.

During loading, the local library and dashboard show progress for OpenVINO models. For Gemma 4 12B on Intel NPU 3720, the percentage tracks the packed projection bytes converted in memory. Other OpenVINO pipelines report completed setup steps and can remain at 50% while compiling. Hover over the bar for the measurement. The bar disappears when loading finishes. Administrators can read `load_percent` and `load_stage` from `GET /v1/models` during loading.

Model rows show the selected backend, execution device or pipeline target, last latency, throughput, queued requests and countdown. The verification label requires an actual result plus OpenVINO graph execution device information. For GenAI, a pipeline target does not identify the device for every operator. Registrations and weights persist across launches. Loaded model sessions end when Nexus closes. Desktop chats persist in `%LOCALAPPDATA%\Nexus\chats` (or `chats` under `NEXUS_HOME`). The Chat tab reopens the selected conversation after a restart or upgrade. The sidebar lists previous conversations even if their model is unloaded. New chat starts a separate thread. Sent images leave a small local preview in the conversation file. Nexus omits the original attachment, its path and unsent drafts. For NPU chat, older turns may be omitted from a request to fit the model's input limit. This leaves the saved conversation intact. Each slot accepts up to 16 outstanding requests. NPU inference is serialized. Reload builds a replacement before releasing the previous session and can temporarily require extra memory.

## Server and CLI

A new desktop or headless profile accepts requests from local clients on the loopback listener without a user key. This mode only grants ordinary access to enabled models. Other processes on the computer can use them. Do not send a placeholder Authorization header. Browser-origin requests cannot use anonymous access.

In **Server → API keys**, enter a unique name, choose a lifetime from one hour to one year and select **Generate key**. Copy the key before selecting **Done** or leaving Server. Nexus persists the name, expiry and a hash under the profile's `api-keys` directory. Use `Authorization: Bearer <key>` or `X-Api-Key`. Generating the first key immediately requires authentication. **Revoke** invalidates a key for subsequent requests. Expiration and revocation keep authentication enabled. To allow local access without a key again, remove all entries and select **Allow local access without a key**.

An optional `NEXUS_API_KEY` remains active independently of named keys and disables anonymous access. Administrator operations always require the separate admin key. Copy it from Server or set `NEXUS_ADMIN_KEY` before launching Nexus. Otherwise it rotates on launch. LAN clients must authenticate, even when loopback access is anonymous.

```powershell
.\nexus.exe probe | Out-String
.\nexus.exe register --id assistant --model C:\Models\LFM2.5-1.2B-Instruct-int4-gq-ov --task chat --backend NPU --idle 15 | Out-String
.\nexus.exe infer --id assistant --prompt "What is 2+2?" | Out-String
.\nexus.exe desktop --load assistant
```

For a headless session, use a new PowerShell window. Retain the keys in the client or a secret store. The following commands create fresh credentials in the current shell.

```powershell
$env:NEXUS_API_KEY = [guid]::NewGuid().ToString('N')
$env:NEXUS_ADMIN_KEY = [guid]::NewGuid().ToString('N')
$headers = @{Authorization = "Bearer $env:NEXUS_API_KEY"}
$server = Start-Process -FilePath .\nexus.exe -ArgumentList 'serve --load assistant --port 8080' -PassThru -WindowStyle Hidden
# Once the model has loaded
Invoke-RestMethod http://127.0.0.1:8080/v1/models -Headers $headers
$body = @{ model='assistant'; messages=@(@{role='user'; content='Hello'}) } | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -Headers $headers -ContentType application/json -Body $body
```

Repeat `--load ID` to preload more models. `run --model PATH --task chat --backend NPU --prompt "Hello"` runs an export. `infer --id ID --input request.json` accepts the task payload. The existing GGUF CLI and separate Linux server remain available. Their original single-model API documentation applies to `nexus-server`.

- Local clients use `http://127.0.0.1:8080/v1` for OpenAI or `http://127.0.0.1:8080` for Ollama.
- Docker Desktop clients on Windows can use `http://host.docker.internal:8080/v1`. For Open WebUI configure the OpenAI base URL and user key. The Windows process owns the NPU. No NPU device passthrough is needed for this setup.
- LAN is off by default. Enable it in **Server** or add `--lan 192.168.1.10:8443` with the actual private adapter address. Any environment keys must have at least 16 characters for LAN access. This adds an HTTPS listener and keeps plain HTTP on loopback. No firewall rules are changed.
- Automatic certificates live under `tls\<address>`. Share only `certificate.pem` with trusted clients and verify it before trusting it. For custom PEM material supply both `--cert chain.pem --key private.pem`. Protect the data directory and private keys. Stop the server before changing listeners.

### Supported API subset

| Route | Request and result |
| --- | --- |
| GET `/v1/models`, `/api/tags`, `/api/ps` | Available IDs or resident models. Admin listings include unloaded registrations where appropriate. |
| POST `/v1/chat/completions`, `/v1/completions` | String messages or prompt, optional max_tokens and stream. OpenAI SSE with a final [DONE]. Vlm accepts a text part and a base64 image data URL in the final message. |
| POST `/api/chat`, `/api/generate` | Ollama messages or prompt, optional options.num_predict. NDJSON by default. Set stream to false for JSON. Admin keep_alive zero can unload a model. |
| POST `/v1/embeddings`, `/api/embed` | input string or string array. Float vectors. |
| POST `/v1/audio/transcriptions` | Multipart model and file, mono or stereo PCM16 WAV. |
| POST `/v1/audio/speech` | input text. Model default voice, WAV only. |
| POST `/v1/images/generations` | prompt. Base64 PNG, 512 × 512. |
| POST `/v1/vision/detect` | image as base64. YOLOv8 COCO labels, confidence and pixel boxes. |
| POST `/v1/infer` | inputs object keyed by graph input name. Outputs in graph order. |
| GET `/health`, `/metrics`, `/v1/backends` | Health, per-model JSON metrics and supported backend modes. |
| POST `/v1/model/load`, `/v1/model/reload`, `/v1/model/unload` | Admin only. Provide `{"model":"assistant"}`. Paths cannot be registered remotely. |

All inference requests require a model ID. The body limit is 32 MiB. This beta uses greedy text generation. Tool calls, arbitrary sampling options, remote image URLs, remote model installation and full protocol parity are outside this subset. NPU LFM uses a 512-token prompt budget. Keep conversations short or start a new chat. Embeddings use up to 128 input tokens.

## Local MCP server

In **Server**, select **Copy MCP config**. Import the JSON in a trusted client that accepts an `mcpServers` configuration. For other clients, use the installed absolute path to `nexus.exe` as the command and `mcp` as the sole argument. Restart the client after registering models. A separate stdio process reads the registry on startup and loads models on demand. Running the same model in Desktop and MCP consumes memory in each process. The HTTP server may stay off.

Use `list_models` to find each registered ID, task, tool and backend. Pass the ID as `model` to the corresponding tool. The HTTP admin key can load a registered model on its first inference request. User keys can only use models enabled by the operator. Both HTTP and MCP have a 32 MiB request limit including base64 overhead.

| Task | MCP tool and other arguments | HTTP endpoint |
|---|---|---|
| Chat | `chat` with text, optional max_tokens | /v1/chat/completions |
| Embedding | `embed` with text | /v1/embeddings |
| Recognition | `transcribe` with base64 WAV audio, optional language | /v1/audio/transcriptions |
| Synthesis | `speech` with text | /v1/audio/speech |
| Detection | `detect` with base64 JPEG or PNG image | /v1/vision/detect |
| Image generation | `generate_image` with text | /v1/images/generations |
| Visual chat | `visual_chat` with text, base64 image, optional max_tokens | /v1/chat/completions |
| Tensor | `infer` with named numeric inputs | /v1/infer |

Use raw base64 in MCP requests. Speech and image generation return native MCP audio and image blocks. Video catalog links do not have an inference engine.
Run `python packaging/windows/verify_mcp.py <exe> <fixtures>` with the extended fixtures including `vit_tiny_cls-int8-ov/vit_tiny_cls.xml` and its matching BIN.

## Image playground

Choose **Images** or select **Try** on a supported image catalog entry. Load a local JPEG or PNG for YOLOv8n detection. Boxes show the predicted class and confidence. In **Text to image**, enter a prompt and generate a 512 × 512 PNG with Stable Diffusion. Select **Save PNG** to keep it. Each mode retains its own last preview. The progress bar counts scheduler evaluations, which can exceed the requested number of steps. Cancel takes effect at the next evaluation boundary. Model compilation, queueing and decoding can leave the NPU idle.

## Build the Windows setup wizard

Use NSIS 3.11 or later with `makensis.exe` on PATH. The wizard uses a per-user installation, defaults to `%LOCALAPPDATA%\Programs\Nexus` and supports English and Turkish. Close all Nexus instances before updating. Use the original installation directory for updates.


Use Windows x64, stable Rust MSVC, Visual Studio C++ Build Tools, CMake, libclang and CPython 3.12 x64 with its complete standard library. Set `LIBCLANG_PATH` to the directory containing libclang.dll if needed. Run from a fresh checkout in Developer PowerShell so an earlier dynamic CMake cache is not reused. The CRT path must point to your redistributable x64 VC143 directory. Review the applicable redistribution terms before distribution.

```powershell
$env:LLAMA_STATIC_CRT = "1"
$env:LLAMA_LIB_PROFILE = "Release"
$env:CMAKE_MSVC_RUNTIME_LIBRARY = "MultiThreaded"
$env:_CL_ = "/MT"
$env:RUSTFLAGS = "-C target-feature=+crt-static"
$env:CMAKE_POLICY_VERSION_MINIMUM = "3.5"
cargo build --locked --target x86_64-pc-windows-msvc --release --features cuda --bin nexus
py -3.12 -m venv .runtime
$python = ".\.runtime\Scripts\python.exe"
& $python -m pip install openvino==2026.5.1 openvino-genai==2026.5.1.0 openvino-tokenizers==2026.5.1.0 openvino-telemetry==2026.5.1 numpy==2.5.5 Pillow==13.0.0 packaging==26.4
$crt = Join-Path $env:VCToolsRedistDir "x64\Microsoft.VC143.CRT"
& $python packaging/windows/runtime.py $crt runtime.zip
& $python packaging/windows/notices.py runtime.zip
& $python packaging/windows/installer.py target/x86_64-pc-windows-msvc/release/nexus.exe runtime.zip dist
```

The online builder uses the pinned versions in `wheels.json`, `online_plan.py` and `llama_runtime.py`. Supply `--llama-cache PATH` to reuse verified build archives. Use `--offline` for a self-contained CUDA installer. The online installer can be tested with `/S /LAYOUT /D=C:\Temp\NexusTest` in an empty directory. This skips registry changes, shortcuts and uninstaller creation. Keep the destination argument last.

The installer expects an unmodified Cargo executable and a runtime ZIP including the Rust license index. The installed application reads `runtime/python.exe` from its installation directory. For development, set `NEXUS_PYTHON` to a trusted interpreter. The legacy portable packager remains available for older deployments.

To exercise the installer on a clean disposable Windows account, run the following command with a trusted local build. This installs twice into an isolated path, checks the registered model, probes devices, uninstalls and verifies user data retention.

```powershell
py -3.12 packaging/windows/check_setup.py dist/Nexus-0.3.0-beta.16-Windows-x64-WebSetup.exe C:\fixtures\SmolLM2.gguf
```

## Voice chat

Close Nexus and any Nexus MCP processes before upgrading. In Audio, choose Voice chat, a multilingual Whisper model, a language and a chat model. For Intel NPU, use OpenVINO Whisper base and Qwen2.5-1.5B-Instruct INT4 with NPU selected for each model. Check both device labels after the first reply. Windows reads the response using an installed system voice for the selected language.

Allow desktop apps to use the microphone in Windows privacy settings. Select Start microphone, speak and choose Stop and send. Recording sends automatically after 60 seconds. Cancel or leave Audio to discard a recording. Select Text reply only to mute spoken replies.


Gemma 4 12B is available under **Models → NPU → Chat** as an experimental [OpenVINO INT4 package](https://huggingface.co/OpenVINO/gemma-4-12B-it-int4-ov). The download is about 8 GB. Runtime memory use can be higher. On Intel 3720, Nexus converts the grouped INT4 projections to per-channel INT8 in RAM. The NPU runs the linear projections and output head. The CPU handles attention, normalization and sampling. This compatibility mode supports direct text replies with a 1,024-token limit including the reply. Allow about 20 GB of free RAM during loading. The original download is unchanged. The GPU catalog lists the separate GGUF version.

Gemma 4 E2B is under **Models → NPU → Chat**. Use the OpenVINO INT4 channel-wise export. Choose Chat when importing for text or voice replies. NPU compatibility mode uses a consistent graph configuration for prompt processing and decoding. Test with `python packaging/windows/verify_gemma.py <exe> <model-directory>` on an Intel NPU. To use the same weights on CPU, import the folder again with a different ID and choose CPU. Check the reply device after changing models.
