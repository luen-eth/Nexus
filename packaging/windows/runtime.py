"""Build the isolated offline runtime from an x64 CPython 3.12 virtual environment."""
from pathlib import Path
import hashlib
import sys
import sysconfig
import zipfile
import shutil

assert sys.version_info[:2] == (3, 12) and sys.platform == "win32"
root = Path(sys.base_prefix)
site = Path(sysconfig.get_path("purelib"))
crt, output = map(Path, sys.argv[1:3])
allowed = ("openvino", "openvino_genai", "openvino_telemetry", "openvino_tokenizers",
           "numpy", "numpy.libs", "PIL", "packaging")
with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
    def directory(path, prefix):
        for entry in sorted(path.rglob("*")):
            if not entry.is_file() or entry.suffix in (".lib",".pdb",".pyc",".h",".hpp",".pyi",".exe"):
                continue
            sub = entry.relative_to(path)
            if set(sub.parts).intersection({"test","tests","__pycache__","site-packages","idlelib","tkinter","ensurepip","turtledemo"}):
                continue
            z.write(entry, (Path(prefix) / sub).as_posix())
    for item in ["python.exe","python3.dll","python312.dll","LICENSE.txt"]:
        z.write(root / item, item)
    z.writestr("python312._pth","Lib\nDLLs\npackages\n.\n")
    for dll in crt.glob("*.dll"):
        z.write(dll,dll.name)
    directory(root / "Lib","Lib")
    directory(root / "DLLs","DLLs")
    for entry in site.iterdir():
        if entry.name in allowed or (entry.name.endswith(".dist-info") and entry.name.startswith(("openvino","numpy-","pillow-","packaging-"))):
            directory(entry,"packages/"+entry.name)
    z.writestr("NOTICES.txt","Nexus offline inference runtime. See LICENSE.txt for CPython, packages/*dist-info for licenses and third-party notices. Microsoft Visual C++ runtime components are distributed with the application.")
print(output,output.stat().st_size,hashlib.sha256(output.read_bytes()).hexdigest())
