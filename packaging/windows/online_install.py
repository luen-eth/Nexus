"""Run with the installer's isolated CPython. Download before touching the installation."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request
import zipfile


def progress(phase, done, total):
    target = os.environ.get("NEXUS_UPDATE_PROGRESS")
    if not target:
        return
    pct = min(100, done * 100 // max(1, total))
    path = Path(target)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(f"{phase} {pct}", encoding="ascii")
        tmp.replace(path)
    except OSError:
        # A status file must never interrupt a transaction.
        pass


def log(message):
    print(message, flush=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def has_cuda():
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except (OSError, AttributeError):
        return False


def download(asset, folder):
    url = asset["url"]
    name = url.split("/")[-1]
    path = folder / name
    size = asset["size"]
    if path.is_file() and path.stat().st_size == size and digest(path) == asset["sha256"]:
        log("Verified / Dogrulandi: " + name)
        return path
    for attempt in range(3):
        try:
            log(f"Downloading / Indiriliyor: {name} ({size/1e6:.1f} MB)")
            request = urllib.request.Request(url, headers={"User-Agent": "Nexus-Windows-Setup"})
            with urllib.request.urlopen(request, timeout=60) as res, path.open("wb") as out:
                if not res.url.startswith("https://"):
                    raise ValueError("HTTPS required")
                sha = hashlib.sha256()
                received = 0
                mark = 10
                while chunk := res.read(512 * 1024):
                    received += len(chunk)
                    if received > size:
                        raise ValueError("Archive exceeds expected size")
                    sha.update(chunk)
                    out.write(chunk)
                    progress("component", received, size)
                    if size > 8_000_000 and received * 100 >= mark * size:
                        log(f"  {received * 100 // size}%  {received / 1e6:.1f} / {size / 1e6:.1f} MB")
                        mark += 10
            if received != size or sha.hexdigest() != asset["sha256"]:
                raise ValueError("SHA-256 verification failed: " + name)
            return path
        except (OSError, EOFError) as e:
            if attempt == 2:
                raise
            log(f"Retry / Tekrar: {e}")
            time.sleep(2 ** attempt)


def commit(dest, files, backup):
    # Keep previous versions until all replacements succeed, including locked DLL failures.
    changed = []
    try:
        updating = bool(os.environ.get("NEXUS_UPDATE_PROGRESS"))
        # Windows permits renaming a running executable but not overwriting it.
        # Prepare the replacement on the same volume before swapping it last.
        exe = Path("nexus.exe")
        items = list(files.items())
        if updating:
            items.sort(key=lambda item: item[0] == exe)
        progress("patch", 0, len(items))
        for i, (rel, source) in enumerate(items, 1):
            target = dest / rel
            if not target.resolve().is_relative_to(dest) or target.is_symlink():
                raise ValueError("Invalid destination: " + str(target))
            target.parent.mkdir(parents=True, exist_ok=True)
            if updating and rel == exe:
                previous = dest / ".nexus-previous.exe"
                replacement = dest / ".nexus-incoming.exe"
                if previous.exists() or previous.is_symlink():
                    raise OSError("Previous Nexus update is still active")
                with replacement.open("xb") as out:
                    try:
                        with source.open("rb") as src:
                            shutil.copyfileobj(src, out)
                    except Exception:
                        out.close()
                        replacement.unlink(missing_ok=True)
                        raise
                try:
                    if digest(replacement) != digest(source):
                        raise ValueError("Corrupt staged executable")
                    target.rename(previous)
                    try:
                        replacement.rename(target)
                    except Exception:
                        previous.rename(target)
                        raise
                finally:
                    replacement.unlink(missing_ok=True)
                progress("patch", i, len(items))
                continue
            old = None
            if target.exists():
                if not target.is_file():
                    raise ValueError(str(target))
                old = backup / rel
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(target, old)
            changed.append((target, old))
            if source is not None:
                shutil.copyfile(source, target)
            progress("patch", i, len(items))
    except Exception:
        for target, old in reversed(changed):
            target.unlink(missing_ok=True)
            if old:
                shutil.move(old, target)
        raise


def install(stage, dest):
    groups = json.loads((stage / "plan.json").read_text(encoding="utf8"))
    mode = "cuda" if has_cuda() else "cpu"
    log("Nexus: llama.cpp " + mode.upper() + " + OpenVINO")
    core = stage / "core"
    changes = {p.relative_to(core): p for p in core.rglob("*") if p.is_file()}
    packages = groups["common"] + groups[mode]
    if os.environ.get("NEXUS_UPDATE_PROGRESS"):
        if not (dest / "nexus-installed.txt").is_file() or not (dest / "nexus.exe").is_file():
            raise ValueError("No Nexus installation to update")
        for rel, source in list(changes.items()):
            current = dest / rel
            if rel != Path("nexus.exe") and current.is_file() and current.stat().st_size == source.stat().st_size and digest(current) == digest(source):
                del changes[rel]
    expected = {p for a in packages for p in a["files"]}
    # A CPU upgrade must not retain a stale CUDA backend in the worker directory.
    for a in groups["cuda"]:
        for rel, (_, size, sha) in a["files"].items():
            path = dest / rel
            if rel not in expected and path.is_file() and digest(path) == sha:
                changes[Path(rel)] = None
    for number, asset in enumerate(packages, 1):
        log(f"[{number}/{len(packages)}] " + asset["url"].split("/")[-1])
        progress("verify", number - 1, len(packages))
        missing = {}
        for rel, (member, size, sha) in asset["files"].items():
            path = dest / rel
            if path.is_file() and path.stat().st_size == size and digest(path) == sha:
                continue
            missing[rel] = member
        if not missing:
            log("Already verified / Zaten kurulu")
            continue
        archive = download(asset, stage)
        with zipfile.ZipFile(archive) as z:
            for rel, member in missing.items():
                source = stage / "verified" / rel
                source.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as src, source.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if digest(source) != asset["files"][rel][2]:
                    raise ValueError("Runtime file verification failed")
                changes[Path(rel)] = source
    progress("verify", len(packages), len(packages))
    log("Installing / Kuruluyor...")
    commit(dest, changes, stage / "backup")
    log("OK")


if __name__ == "__main__":
    try:
        install(Path(__file__).resolve().parent, Path(sys.argv[1]).resolve())
    except Exception as exc:
        log(f"ERROR: {exc}")
        sys.exit(1)
