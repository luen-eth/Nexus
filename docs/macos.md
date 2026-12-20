# Nexus Desktop for macOS

The desktop runs a local model registry and a loopback API. CPU mode runs supported GGUF models without Python or a separate server.

The 0.3.0-beta.1 arm64 disk image passed Apple M2 checks for installer choices, package extraction, native CPU and Metal detection, icon licensing and a Metal server completion. The standalone PKG matched the package inside the DMG byte for byte. System-wide installation and Intel hardware remain separate checks.

## Install from a disk image

1. Choose the `arm64` image for Apple Silicon or `x86_64` for Intel. The installer requires macOS 13 or later.
2. Quit Nexus before upgrading. Open the DMG and double-click **Install Nexus.pkg**.
3. Follow the macOS Installer introduction and license pages. Choose **Install** and approve the installation on the system volume.
4. Eject the image and launch **Nexus** from Applications. Open **Models** to import a GGUF or use the catalog. The package includes no model weights.

The installer replaces `/Applications/Nexus.app` on upgrade. It leaves the default library at `~/Library/Application Support/Nexus` and installs no launch daemon. For a portable local build, extract the ZIP and open the app from its extracted folder.

## Choose a backend

- **Auto** tries Metal for GGUF files and falls back to CPU if the model cannot load on Metal.
- **Metal** requires a Metal GPU and runs generation through llama.cpp. Each request starts a fresh context capped at 4,096 tokens or the model training context, whichever is smaller. Generation uses greedy sampling.
- **CPU** selects the Rust engine. It supports a narrower set of GGUF architectures.

The original standalone `nexus-server` and legacy CLI commands use a separate backend selector. For Metal, use Nexus.app or the bundled `nexus infer` and `nexus serve` commands.

## Build and launch

Install the Xcode command line tools, Rust 1.88 or newer, CMake and Python 3. Use a native terminal on the target Mac. From the repository root run

```sh
python3 packaging/macos/test_installer.py
bash packaging/macos/build.sh
(cd target/macos && shasum -a 256 -c *.sha256)
```

The DMG, standalone copy of the same PKG, ZIP and checksum file are written under `target/macos`, or `$CARGO_TARGET_DIR/macos` if configured. The native arm64 release enables llama.cpp Metal, uses an Apple M1 CPU baseline and thin LTO, and retains Accelerate vDSP for dense CPU projection rows of at least 32 elements. Smaller rows use the scalar kernel.

By default the app is ad hoc signed and the PKG is unsigned. For a distribution build set `NEXUS_APP_IDENTITY` to your Developer ID Application identity and `NEXUS_INSTALLER_IDENTITY` to your Developer ID Installer identity. Signing requires the identities in the build keychain. Notarization and stapling remain separate release steps. Do not distribute an unverified development build.

## Verify the installer

The following test mounts the image read-only, checks Installer choices, extracts the payload, verifies the app signature and icon, and runs a native hardware probe with a temporary library. Use the specific image path when several builds are present.

```sh
python3 packaging/macos/check_dmg.py target/macos/*.dmg
```

Use `--install` only with your own trusted build on a disposable test Mac with non-interactive sudo. It runs the real system installer, verifies the receipt and probes the installed binary. It refuses an existing app or receipt and leaves the test installation in place.

```sh
python3 packaging/macos/check_dmg.py target/macos/*.dmg --install
```

For an end-to-end generation test, add `--model /path/to/model.gguf --backend Metal` to either command on a Metal-capable Mac. SmolLM2 135M Instruct Q8_0 is a small fixture. Use `--backend CPU` for a CPU-compatible fixture.

For isolated CLI tests set `NEXUS_HOME` to a writable directory. To verify the installed app directly, run

```sh
/Applications/Nexus.app/Contents/MacOS/nexus probe
/Applications/Nexus.app/Contents/MacOS/nexus infer --model /path/to/model.gguf --backend Metal --prompt 'The capital of France is' -n 8
python3 packaging/macos/smoke.py /Applications/Nexus.app /path/to/model.gguf Metal
```

The smoke test creates a temporary library, starts the packaged server with separate ephemeral API keys, checks model readiness and a completion, and shuts the server down. It does not download a model.

## Voice chat

Voice chat needs a configured OpenVINO runtime for Whisper, a local chat model and a system voice for the selected language. On Apple Silicon, select a Metal-compatible GGUF chat model. Choose Audio, Voice chat and Start microphone. Allow microphone access when macOS prompts you. Choose Stop and send to submit the recording locally. After 60 seconds it submits automatically. Cancel or leave Audio to discard a recording.

## Local server keys

A fresh profile with no configured API key accepts local requests for enabled models. Choose **Server → API keys**, enter a name and lifetime and select **Generate key**. Copy it before leaving the page. Keys can be revoked individually. Expired keys stop working even if no other keys remain. LAN and administrative requests always require authentication. The [key management instructions](windows.md) apply to both desktop platforms.
