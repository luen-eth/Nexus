"""Pinned llama.cpp CUDA worker and its redistributable dependencies."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile

RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13549/"
ASSETS = {
    "llama-b13549-bin-win-cuda-13.5-x64.zip": "9c0cfd483169b12f8aeaa8a42e334adeb7128b36cc4a16d6862ef774a82083e0",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "llama-license": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    "cudart-license.zip": "ef9747b13bd2c2c199a5f2756b56c94d0b5acf04556ce95ef4649122ee9b752a",
}
LICENSES = {
    "llama-license": "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13549/LICENSE",
    "cudart-license.zip": "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.5.37-archive.zip",
}
REQUIRED = {
    "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "ggml-cpu-x64.dll",
    "libomp.dll", "LICENSE-LLVM-OpenMP", "llama-common.dll", "llama.dll",
    "llama-server.exe", "llama-server-impl.dll", "llama-fit-params.exe",
    "llama-fit-params-impl.dll", "mtmd.dll", "cublas64_13.dll",
    "cublasLt64_13.dll", "cudart64_13.dll",
}


def stage_llama(dest: Path, cache: Path):
    dest.mkdir()
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in ASSETS.items():
        path = cache / name
        if not path.exists():
            urllib.request.urlretrieve(LICENSES.get(name, RELEASE + name), path)
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {name}")
        if name == "llama-license":
            shutil.copyfile(path, dest / "LICENSE-llama.txt")
            continue
        with zipfile.ZipFile(path) as archive:
            for item in archive.namelist():
                file = Path(item).name
                if name == "cudart-license.zip":
                    if file != "LICENSE":
                        continue
                    file = "LICENSE-CUDA.txt"
                elif file not in REQUIRED and not (file.startswith("ggml-cpu-") and file.endswith(".dll")):
                    continue
                with archive.open(item) as src, (dest / file).open("xb") as out:
                    shutil.copyfileobj(src, out)
    missing = (REQUIRED | {"LICENSE-CUDA.txt"}) - {p.name for p in dest.iterdir()}
    if missing:
        raise ValueError(f"Missing llama.cpp files: {missing}")
