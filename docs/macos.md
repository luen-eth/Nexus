# Nexus Desktop for macOS

Tested on Apple M2 with macOS 15.8. The app runs the shared Rust desktop, a local model registry and a loopback API. CPU mode runs supported GGUF models without Python or a separate server. Apple Silicon uses Accelerate vDSP for dense CPU projection rows of 32 or more elements. Smaller rows retain the scalar kernel.

## Build and launch

Install the Xcode command line tools, Rust 1.88 or newer and CMake. From the repository root run:

```sh
packaging/macos/build.sh
```

Extract the ZIP under `target/macos` and open Nexus.app. This is an ad hoc signed local build without Developer ID notarization. For a distribution build, sign and notarize with your Apple developer account before sharing. The archive contains no model weights. Import a compatible GGUF or use the model catalog. Start with SmolLM2 135M Instruct Q8_0 for a small test.

The default library is `~/Library/Application Support/Nexus`. For isolated CLI tests set `NEXUS_HOME` to a writable directory. To verify a local build after extraction:

```sh
Nexus.app/Contents/MacOS/nexus probe
Nexus.app/Contents/MacOS/nexus infer --model /path/to/model.gguf --backend CPU --prompt 'The capital of France is' -n 8
python3 packaging/macos/smoke.py Nexus.app /path/to/model.gguf CPU
```

The smoke test creates a temporary library, starts the packaged server with separate ephemeral API keys, checks model readiness and a completion, and shuts the server down. It does not download a model.
