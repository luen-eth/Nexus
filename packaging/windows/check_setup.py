"""Run the trusted setup on a disposable Windows account without a prior Nexus install."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import tempfile
import winreg

KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Nexus"
LINK = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Nexus.lnk"


def current_install():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as key:
            return Path(winreg.QueryValueEx(key, "InstallLocation")[0])
    except FileNotFoundError:
        return None


def check(setup, model):
    if current_install() or LINK.exists():
        raise SystemExit("Use a clean Windows user profile.")
    with tempfile.TemporaryDirectory(prefix="Nexus test ") as tmp:
        directory = Path(tmp) / "Nexus Desktop"
        home = Path(tmp) / "User data"
        env = dict(os.environ, NEXUS_HOME=str(home))
        env.pop("NEXUS_PYTHON", None)

        def run(command):
            return subprocess.run(command, check=True, env=env, capture_output=True,
                                  timeout=1200).stdout

        # NSIS parses /D and _?= as the unquoted remainder of the command line.
        install = f'"{setup}" /S /D={directory}'
        binary = directory / "nexus.exe"
        sentinel = directory / "user-file.txt"
        registry = home / "models.json"
        try:
            run(install)
            assert current_install() == directory and LINK.exists()
            assert (directory / "runtime/python.exe").is_file()
            sentinel.write_text("preserve")
            assert (directory / "llama/llama-server.exe").is_file()
            assert (directory / "llama/llama-fit-params.exe").is_file()
            # Simulate an existing library from before catalog-only registration.
            home.mkdir(exist_ok=True)
            registry.write_text(json.dumps([dict(id="fixture", path=str(model), task="chat",
                                                  backend="Auto", idle=5)]))
            saved = registry.read_bytes()
            run(install)
            assert registry.read_bytes() == saved
            assert "CPU" in json.loads(run([binary, "probe"]))
            assert not (home / "runtime").exists()
        finally:
            if current_install() == directory:
                run(f'"{directory / "Uninstall.exe"}" /S _?={directory}')
        assert not current_install() and not LINK.exists()
        assert not binary.exists() and not (directory / "runtime").exists()
        assert registry.read_bytes() == saved and sentinel.read_text() == "preserve"
    print("Install, upgrade, bundled runtime, uninstall and preservation passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setup", type=Path)
    parser.add_argument("model", type=Path, help="A local GGUF fixture")
    args = parser.parse_args()
    check(args.setup.resolve(strict=True), args.model.resolve(strict=True))
