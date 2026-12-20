# Nexus Desktop for macOS

Tested on Apple M2 with macOS 15.8. The app runs the shared Rust desktop, a local model registry and a loopback API. CPU mode runs supported GGUF models without Python or a separate server. Apple Silicon uses Accelerate vDSP for dense CPU projection rows of 32 or more elements. Smaller rows retain the scalar kernel.

## Choose a backend

- **Auto** tries Metal for GGUF files and falls back to CPU if the model cannot load on Metal.
- **Metal** requires a Metal GPU and runs generation through llama.cpp. Each request starts a fresh context capped at 4,096 tokens or the model training context, whichever is smaller. Generation uses greedy sampling.
- **CPU** selects the Rust engine. It supports a narrower set of GGUF architectures.

The original standalone `nexus-server` and legacy CLI commands use a separate backend selector. For Metal, use Nexus.app or the bundled `nexus infer` and `nexus serve` commands.

## Build and launch

Install the Xcode command line tools, Rust 1.88 or newer and CMake. From the repository root run:

```sh
packaging/macos/build.sh
```

Extract the ZIP under `target/macos` and open Nexus.app. This is an ad hoc signed local build without Developer ID notarization. For a distribution build, sign and notarize with your Apple developer account before sharing. The archive contains no model weights. Import a compatible GGUF or use the model catalog. Start with SmolLM2 135M Instruct Q8_0 for a small test.

The default library is `~/Library/Application Support/Nexus`. For isolated CLI tests set `NEXUS_HOME` to a writable directory. To verify a local build after extraction:

```sh
Nexus.app/Contents/MacOS/nexus probe
Nexus.app/Contents/MacOS/nexus infer --model /path/to/model.gguf --backend Metal --prompt 'The capital of France is' -n 8
python3 packaging/macos/smoke.py Nexus.app /path/to/model.gguf Metal
```

The smoke test creates a temporary library, starts the packaged server with separate ephemeral API keys, checks model readiness and a completion, and shuts the server down. It does not download a model.
