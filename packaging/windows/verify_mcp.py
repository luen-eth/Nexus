"""Exercise the eight MCP tasks with verify.py fixtures and a local ViT graph."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

exe, root = (Path(p).resolve(strict=True) for p in sys.argv[1:])
image = base64.b64encode((root / "bus.jpg").read_bytes()).decode()
audio = base64.b64encode((root / "jfk.wav").read_bytes()).decode()
cases = [
    ("chat", "chat", "SmolLM2.gguf", {"text": "Say hello.", "max_tokens": 15}),
    ("embedding", "embed", "bge-base-en-v1.5-int8-ov", {"text": "test"}),
    ("whisper", "transcribe", "whisper-base-fp16-ov", {"audio": audio, "language": "en"}),
    ("detect", "detect", "yolov8n.onnx", {"image": image}),
    ("tensor", "infer", "vit_tiny_cls-int8-ov/vit_tiny_cls.xml",
     {"inputs": {"image": [[[[0]*224]*224]*3]}}),
    ("speech", "speech", "speech-t5-tts-ov", {"text": "Hello from Nexus."}),
    ("vlm", "visual_chat", "Qwen3-VL-2B-Instruct-int4-ov",
     {"text": "Which vehicle is in this image?", "image": image, "max_tokens": 30}),
    ("image", "generate_image", "stable-diffusion-v1-5-int8-ov", {"text": "A red apple"}),
]


def request(method, index=None, **params):
    msg = dict(jsonrpc="2.0", method=method, params=params)
    if index is not None:
        msg["id"] = index
    return (json.dumps(msg) + "\n").encode()


with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, NEXUS_HOME=home)
    env.pop("NEXUS_PYTHON", None)
    for task, tool, path, args in cases:
        subprocess.run([exe, "register", "--model", root/path, "--id", task, "--backend",
                        "CPU", "--task", task], env=env, capture_output=True, check=True)
    # One process per case keeps large model sessions from competing for RAM.
    for task, tool, path, args in cases:
        data = (request("initialize", 0, protocolVersion="2025-11-25", capabilities={},
                        clientInfo={"name": "test", "version": "1"}) +
                request("notifications/initialized") + request("tools/list", 1) +
                request("tools/call", 2, name="list_models", arguments={}) +
                request("tools/call", 3, name=tool, arguments=dict(model=task, **args)))
        run = subprocess.run([exe, "mcp"], input=data, env=env, capture_output=True,
                             check=True, timeout=420)
        rows = {r["id"]: r["result"] for r in map(json.loads, run.stdout.splitlines())}
        assert len(rows[1]["tools"]) == 9
        models = json.loads(rows[2]["content"][0]["text"])
        assert {m["tool"] for m in models} == {c[1] for c in cases}
        assert not rows[3]["isError"], rows[3]
        item = rows[3]["content"][0]
        if task in ("speech", "image"):
            assert base64.b64decode(item["data"]).startswith(b"RIFF" if task == "speech" else b"\x89PNG")
        else:
            text = item["text"].lower()
            assert text.strip()
            if task in ("detect", "vlm"):
                assert "bus" in text, text
            if task == "whisper":
                assert "country" in text, text
            if task == "embedding":
                assert len(json.loads(text)[0]) == 768
            if task == "tensor":
                assert len(json.loads(text)[0][0]) == 1000
        print(task, "OK", flush=True)
