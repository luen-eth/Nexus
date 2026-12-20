"""Append the exact, tested offline runtime to a release build."""
import sys
import hashlib
from pathlib import Path
engine, runtime, dest = map(Path, sys.argv[1:4])
payload = runtime.read_bytes()
with dest.open("wb") as f:
    f.write(engine.read_bytes())
    f.write(payload)
    f.write(len(payload).to_bytes(8,"little"))
    f.write(hashlib.sha256(payload).digest())
    f.write(b"NEXUSOV1")
if dest.stat().st_size >= 2**31:
    raise SystemExit("Release asset exceeds GitHub's size limit")
print(dest, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())
