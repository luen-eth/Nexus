"""Collect Rust crate license files from the locked Windows dependency graph."""
import json
from pathlib import Path
import subprocess
import zipfile
import sys

repo = Path(__file__).resolve().parents[2]
metadata = json.loads(subprocess.check_output([
    "cargo", "metadata", "--locked", "--features", "cuda", "--format-version=1",
    "--filter-platform=x86_64-pc-windows-msvc",
], cwd=repo))
nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
pending = [metadata["resolve"]["root"]]
selected = set()
while pending:
    node = pending.pop()
    if node in selected:
        continue
    selected.add(node)
    pending.extend(dep["pkg"] for dep in nodes[node]["deps"]
                   if any(kind["kind"] is None for kind in dep["dep_kinds"]))
index = []
with zipfile.ZipFile(sys.argv[1], "a", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
    if "licenses/INDEX.txt" in archive.namelist():
        raise SystemExit("Build a new runtime ZIP before adding notices")
    for package in metadata["packages"]:
        if package["id"] not in selected:
            continue
        name, version = package["name"], package["version"]
        prefix = f"licenses/{name}-{version}"
        folder = Path(package["manifest_path"]).parent
        matches = [p for p in folder.iterdir()
                   if p.name.upper().startswith(("COPYING", "LICENSE", "LICENCE", "NOTICE", "COPYRIGHT"))]
        if name == "llama-cpp-sys-2":
            matches.extend((folder / "llama.cpp").glob("LICENSE*"))
        if package["license_file"]:
            match = folder / package["license_file"]
            if match not in matches:
                matches.append(match)
        for path in matches:
            for file in ([path] if path.is_file() else path.rglob("*")):
                if file.is_file() and file.is_relative_to(folder):
                    archive.write(file, prefix + "/" + file.relative_to(folder).as_posix())
        index.append(f"{name} {version}   {package['license']}   {package['repository'] or ''}")
    archive.writestr("licenses/INDEX.txt", "\n".join(index))
print("Collected notices for", len(index), "Rust packages")
