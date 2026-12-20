#!/bin/bash
# Build for the host Mac. No network access is required after Cargo fetches dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Darwin ]] || { echo 'Build on macOS' >&2; exit 1; }
arch=$(uname -m)
export MACOSX_DEPLOYMENT_TARGET=13.0
export LLAMA_LIB_PROFILE=Release
export CARGO_PROFILE_RELEASE_LTO=thin
case "$arch" in
  arm64)
    triple=aarch64-apple-darwin
    # Metal's availability checks need compiler-rt even with ThinLTO.
    runtime="$(xcrun clang -print-resource-dir)/lib/darwin/libclang_rt.osx.a"
    [[ -f "$runtime" ]] || { echo "Missing Clang runtime: $runtime" >&2; exit 1; }
    # Scope the CPU flag to Rust. llama.cpp would translate a global flag
    # into -march=apple-m1, which Apple Clang rejects.
    cargo rustc --locked --release --target "$triple" --features llama-cpp-2/metal \
      --bin nexus -- -C target-cpu=apple-m1 -C "link-arg=$runtime"
    ;;
  x86_64)
    [[ $(sysctl -in sysctl.proc_translated || true) != 1 ]] || {
      echo 'Use a native arm64 terminal instead of Rosetta.' >&2; exit 1;
    }
    triple=x86_64-apple-darwin
    cargo build --locked --release --target "$triple" --bin nexus
    ;;
  *) echo "Unsupported host: $arch" >&2; exit 1 ;;
esac
target="${CARGO_TARGET_DIR:-target}"
out="$target/macos"
mkdir -p "$out"
stage=$(mktemp -d "$out/stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
version=$(awk -F '"' '/^version = / {print $2; exit}' Cargo.toml)
python3 packaging/macos/installer.py "$stage" "$version" "$arch"
app="$stage/payload/Nexus.app"
bundle="$app/Contents"
mkdir -p "$bundle/MacOS" "$bundle/Resources"
install -m 755 "$target/$triple/release/nexus" "$bundle/MacOS/nexus"
lipo "$bundle/MacOS/nexus" -verify_arch "$arch"
cp LICENSE "$bundle/Resources/LICENSE"
if [[ -d assets/model-icons ]]; then
  cp assets/model-icons/LICENSE.txt "$bundle/Resources/model-icons-LICENSE.txt"
fi
cp assets/nexus.icns "$bundle/Resources/Nexus.icns"
cp LICENSE "$stage/resources/License.txt"
plutil -lint "$bundle/Info.plist" "$stage/components.plist"
if [[ -n "${NEXUS_APP_IDENTITY:-}" ]]; then
  codesign --force --options runtime --timestamp --sign "$NEXUS_APP_IDENTITY" "$app"
else
  codesign --force --sign - "$app"
fi
codesign --verify --strict --deep "$app"
NEXUS_HOME="$stage/test" "$bundle/MacOS/nexus" probe
base="Nexus-$version-macOS-$arch"
ditto -c -k --keepParent "$app" "$stage/$base.zip"
mkdir "$stage/image"
pkgbuild --root "$stage/payload" --component-plist "$stage/components.plist" \
  --identifier org.luen.nexus.desktop --version "$(plutil -extract CFBundleVersion raw "$bundle/Info.plist")" \
  --install-location /Applications --ownership recommended "$stage/NexusCore.pkg"
pkg="$stage/image/Install Nexus.pkg"
set -- productbuild --distribution "$stage/Distribution.xml" \
  --resources "$stage/resources" --package-path "$stage"
if [[ -n "${NEXUS_INSTALLER_IDENTITY:-}" ]]; then
  set -- "$@" --sign "$NEXUS_INSTALLER_IDENTITY" --timestamp
fi
"$@" "$pkg"
hdiutil create -fs HFS+ -format UDZO -volname "Nexus $version" \
  -srcfolder "$stage/image" "$stage/$base.dmg"
hdiutil verify "$stage/$base.dmg"
mv "$pkg" "$out/$base.pkg"
mv "$stage/$base.zip" "$stage/$base.dmg" "$out/"
(cd "$out" && shasum -a 256 "$base.dmg" "$base.pkg" "$base.zip" > "$base.sha256")
echo "Built $out/$base.dmg, $out/$base.pkg and $out/$base.zip"
