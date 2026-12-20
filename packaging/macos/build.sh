#!/bin/bash
# Build for the host Mac. No network access is required after Cargo fetches dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Darwin ]] || { echo 'Build on macOS' >&2; exit 1; }
cargo build --locked --release --bin nexus
target="${CARGO_TARGET_DIR:-target}"
out="$target/macos"
mkdir -p "$out"
stage=$(mktemp -d "$out/stage.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/Nexus.app"
bundle="$app/Contents"
icons="$stage/Nexus.iconset"
mkdir -p "$bundle/MacOS" "$bundle/Resources" "$icons"
install -m 755 "$target/release/nexus" "$bundle/MacOS/nexus"
cp LICENSE "$bundle/Resources/LICENSE"
for size in 16 32 128 256 512; do
    for scale in 1 2; do
        suffix=""
        if [[ $scale == 2 ]]; then suffix="@2x"; fi
        dim=$((size * scale))
        sips -s format png -z "$dim" "$dim" desktop/nexus_desktop/assets/nexus.svg \
            --out "$icons/icon_${size}x${size}${suffix}.png" >/dev/null
    done
done
iconutil -c icns "$icons" -o "$bundle/Resources/Nexus.icns"
version=$(awk -F '"' '/^version = / {print $2; exit}' Cargo.toml)
cat > "$bundle/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>nexus</string>
<key>CFBundleIdentifier</key><string>org.luen.nexus</string>
<key>CFBundleName</key><string>Nexus</string>
<key>CFBundleIconFile</key><string>Nexus.icns</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>${version%%-*}</string>
<key>CFBundleVersion</key><string>${version%%-*}</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint "$bundle/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict --deep "$app"
NEXUS_HOME="$stage/test" "$bundle/MacOS/nexus" probe
archive="Nexus-$version-macOS-$(uname -m).zip"
ditto -c -k --keepParent "$app" "$stage/$archive"
mv "$stage/$archive" "$out/$archive"
echo "Built $out/$archive"
