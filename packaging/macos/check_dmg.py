"""Check a local Nexus disk image. Installation is opt-in on a fresh test Mac."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import plistlib
import subprocess
import sys
import tempfile

from installer import BUNDLE, RECEIPT


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


@contextmanager
def mounted(image):
    with tempfile.TemporaryDirectory(prefix="nexus-mount-") as folder:
        run("hdiutil", "attach", "-readonly", "-nobrowse", "-mountpoint", folder, image)
        try:
            yield Path(folder)
        finally:
            run("hdiutil", "detach", folder)


def probe(app, home, backend, model):
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    if info["CFBundleIdentifier"] != BUNDLE or info["CFBundleExecutable"] != "nexus":
        raise ValueError("Unexpected bundle identity")
    icon = app / "Contents/Resources/Nexus.icns"
    if icon.read_bytes()[:4] != b"icns":
        raise ValueError("Missing or invalid application icon")
    icons = Path(__file__).resolve().parents[2] / "assets/model-icons"
    if icons.is_dir():
        notice = app / "Contents/Resources/model-icons-LICENSE.txt"
        if notice.read_bytes() != (icons / "LICENSE.txt").read_bytes():
            raise ValueError("Model icon license does not match the build sources")
    binary = app / "Contents/MacOS/nexus"
    run("codesign", "--verify", "--strict", "--deep", app)
    run("lipo", binary, "-verify_arch", platform.machine())
    data = run(binary, "probe", env=dict(os.environ, NEXUS_HOME=str(home)),
               stdout=subprocess.PIPE, timeout=60)
    devices = json.loads(data.stdout)
    expected = {"arm64": "aarch64", "x86_64": "x86_64"}[platform.machine()]
    if devices["CPU"]["architecture"] != expected:
        raise RuntimeError("The application did not run natively")
    print("Native probe passed:", expected, sorted(devices))
    if model:
        run(sys.executable, Path(__file__).with_name("smoke.py"), app, model, backend,
            timeout=360)


def check(args):
    if sys.platform != "darwin":
        raise SystemExit("Run the disk image checks on macOS.")
    installed = Path("/Applications/Nexus.app")
    if args.install:
        exists = subprocess.run(["pkgutil", "--pkg-info", RECEIPT],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if exists.returncode == 0 or installed.exists() or installed.is_symlink():
            raise SystemExit("Use a clean test Mac. Found an existing app or receipt.")
    run("hdiutil", "verify", args.image)
    with mounted(args.image) as volume, tempfile.TemporaryDirectory() as temp:
        pkg = volume / "Install Nexus.pkg"
        if not pkg.is_file() or pkg.is_symlink() or list(volume.glob("*.pkg")) != [pkg]:
            raise ValueError("Expected exactly one Install Nexus.pkg")
        choices = run("/usr/sbin/installer", "-showChoicesXML", "-pkg", pkg, "-target", "/",
                      stdout=subprocess.PIPE)
        plistlib.loads(choices.stdout)
        expanded = Path(temp) / "expanded"
        run("pkgutil", "--expand-full", pkg, expanded)
        apps = list(expanded.rglob("Payload/Nexus.app"))
        if len(apps) != 1 or not (expanded / "Distribution").is_file():
            raise ValueError("Expected a distribution with one Nexus.app payload")
        probe(apps[0], Path(temp) / "payload-home", args.backend,
              None if args.install else args.model)
        if args.install:
            run("sudo", "-n", "/usr/sbin/installer", "-pkg", pkg, "-target", "/")
            run("pkgutil", "--pkg-info", RECEIPT)
            probe(installed, Path(temp) / "install-home", args.backend, args.model)
    print("PASS:", "installed application" if args.install else "disk image and payload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--install", action="store_true",
                        help="Install the trusted build on a disposable Mac using sudo -n")
    parser.add_argument("--model", type=Path, help="Local GGUF for the server smoke test")
    parser.add_argument("--backend", choices=("Auto", "Metal", "CPU"), default="Metal")
    check(parser.parse_args())
