"""Generate the bundle and Installer metadata without an Xcode project."""
from pathlib import Path
import plistlib
import re
import sys
import xml.etree.ElementTree as ET

BUNDLE = "org.luen.nexus"
RECEIPT = BUNDLE + ".desktop"
MINIMUM = "13.0"


def generate(stage, version, arch):
    if arch not in ("arm64", "x86_64"):
        raise ValueError("Unsupported macOS architecture")
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(?:alpha|beta|rc)\.(\d+))?", version)
    if not match:
        raise ValueError("Expected a three-part version with optional prerelease")
    short = match[1]
    build = short + ("b" + match[2] if match[2] else "")
    app = stage / "payload/Nexus.app/Contents"
    app.mkdir(parents=True, exist_ok=True)
    info = dict(CFBundleExecutable="nexus", CFBundleIdentifier=BUNDLE,
                CFBundleName="Nexus", CFBundleIconFile="Nexus.icns",
                CFBundlePackageType="APPL", CFBundleShortVersionString=short,
                CFBundleVersion=build, LSMinimumSystemVersion=MINIMUM,
                NSHighResolutionCapable=True,
                NSMicrophoneUsageDescription="Record speech for local voice conversations when you press the microphone button.")
    (app / "Info.plist").write_bytes(plistlib.dumps(info))
    # Keep updates in /Applications even if an older copy was moved elsewhere.
    component = dict(RootRelativeBundlePath="Nexus.app", BundleIsRelocatable=False,
                     BundleIsVersionChecked=True, BundleHasStrictIdentifier=True,
                     BundleOverwriteAction="upgrade")
    (stage / "components.plist").write_bytes(plistlib.dumps([component]))
    resources = stage / "resources"
    resources.mkdir(exist_ok=True)
    hardware = "Apple Silicon" if arch == "arm64" else "Intel"
    (resources / "Welcome.txt").write_text(
        f"Nexus {version} for {hardware}\n\n"
        "This installer places Nexus.app in Applications. Quit Nexus before upgrading. "
        "Your library and settings are kept separately in your user account.\n\n"
        "Model weights are not included. No background service will be installed.",
        encoding="utf-8")
    (resources / "Finish.txt").write_text(
        "Open Nexus from Applications. In Models, import a local GGUF or use the catalog. "
        "Use Auto to select an available backend. You control when the API starts.",
        encoding="utf-8")
    root = ET.Element("installer-gui-script", {"minSpecVersion": "2"})
    ET.SubElement(root, "title").text = f"Nexus {version}"
    ET.SubElement(root, "options", customize="never", hostArchitectures=arch,
                  requireScripts="false")
    ET.SubElement(root, "domains", enable_anywhere="false",
                  enable_currentUserHome="false", enable_localSystem="true")
    volumes = ET.SubElement(root, "volume-check")
    os_versions = ET.SubElement(volumes, "allowed-os-versions")
    ET.SubElement(os_versions, "os-version", min=MINIMUM)
    for element, name in (("welcome", "Welcome"), ("license", "License"),
                          ("conclusion", "Finish")):
        ET.SubElement(root, element, file=name + ".txt", **{"mime-type": "text/plain"})
    outline = ET.SubElement(root, "choices-outline")
    ET.SubElement(outline, "line", choice="desktop")
    choice = ET.SubElement(root, "choice", id="desktop", title="Nexus", visible="false")
    ET.SubElement(choice, "pkg-ref", id=RECEIPT)
    ET.SubElement(root, "pkg-ref", id=RECEIPT, version=build,
                  onConclusion="none").text = "NexusCore.pkg"
    ET.ElementTree(root).write(stage / "Distribution.xml", encoding="utf-8",
                               xml_declaration=True)


if __name__ == "__main__":
    generate(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
