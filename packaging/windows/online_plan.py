"""Build verified archive maps for the Windows web installer."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile
from llama_runtime import ASSETS, LICENSES, RELEASE, REQUIRED

CPU = "llama-b13549-bin-win-cpu-x64.zip"
CPU_SHA = "f9699ba69070720f0892210eecb2e13520bec4becc3f2f0459f484829f138edf"


def prepare(stage, cache):
    cache.mkdir(parents=True, exist_ok=True)
    groups = {"common": [], "cuda": [], "cpu": []}
    wheels = json.loads(Path(__file__).with_name("wheels.json").read_text())
    sources = [(url, sha, "common") for url, sha, size in wheels]
    sources += [(LICENSES.get(name, RELEASE + name), sha, "cuda")
                for name, sha in ASSETS.items()]
    sources.append((RELEASE + CPU, CPU_SHA, "cpu"))
    for url, sha, group in sources:
        name = next((k for k, v in LICENSES.items() if v == url), url.split("/")[-1])
        path = cache / name
        if not path.exists():
            urllib.request.urlretrieve(url, path)
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Wrong checksum for {name}")
        if name in LICENSES:
            folder = stage / "payload/llama"
            folder.mkdir(exist_ok=True)
            if name == "llama-license":
                shutil.copyfile(path, folder / "LICENSE-llama.txt")
            else:
                with zipfile.ZipFile(path) as archive:
                    license_file = next(i for i in archive.namelist() if i.endswith("/LICENSE"))
                    (folder / "LICENSE-CUDA.txt").write_bytes(archive.read(license_file))
            continue
        files = {}
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                member = info.filename
                file = Path(member)
                if info.is_dir():
                    continue
                if file.is_absolute() or file.drive or ".." in file.parts:
                    raise ValueError(member)
                if name.endswith(".whl"):
                    if file.suffix in {".lib", ".h", ".hpp", ".pyi", ".pdb", ".exe"} or {"test","tests","__pycache__"}.intersection(file.parts):
                        continue
                    target = "runtime/packages/" + member
                elif file.name in REQUIRED or (file.name.startswith("ggml-cpu-") and file.suffix == ".dll"):
                    target = "llama/" + file.name
                else:
                    continue
                with archive.open(info) as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                files[target] = [member, info.file_size, digest]
        if not files:
            raise ValueError(name)
        groups[group].append(dict(url=url, sha256=sha, size=path.stat().st_size, files=files))
    for group in ("cuda", "cpu"):
        needed = {n for n in REQUIRED if group == "cuda" or not n.startswith(("cu", "ggml-cuda"))}
        present = {Path(p).name for a in groups[group] for p in a["files"]}
        if needed - present:
            raise ValueError(needed - present)
    (stage / "plan.json").write_text(json.dumps(groups), encoding="utf8")
    return {Path(p) for assets in groups.values() for a in assets for p in a["files"]}
