"""Exercise a packaged local server with a user-supplied GGUF, in isolation."""
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, build_opener, ProxyHandler

app, model, backend = sys.argv[1:]
binary = Path(app).resolve() / "Contents/MacOS/nexus"
client = build_opener(ProxyHandler({}))
with tempfile.TemporaryDirectory() as home:
    key = secrets.token_hex(24)
    env = dict(os.environ, NEXUS_HOME=home, NEXUS_API_KEY=key,
               NEXUS_ADMIN_KEY=secrets.token_hex(24))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    def request(path, data=None):
        body = json.dumps(data).encode() if data else None
        req = Request(f"http://127.0.0.1:{port}{path}", data=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        with client.open(req, timeout=90) as response:
            return json.load(response)

    process = subprocess.Popen([binary, "serve", "--model", Path(model).resolve(),
                                "--id", "smoke", "--backend", backend, "--port", str(port)], env=env)
    try:
        for _ in range(480):
            if process.poll() is not None:
                raise RuntimeError("Server exited during startup")
            try:
                health = request("/health")
                break
            except OSError as error:
                if not isinstance(getattr(error, "reason", None), ConnectionRefusedError):
                    raise
                time.sleep(0.25)
        else:
            raise TimeoutError("Server startup exceeded two minutes")
        assert health["model_loaded"], health
        models = request("/v1/models")["data"]
        slot = next(item for item in models if item["id"] == "smoke")
        if backend.lower() != "auto":
            assert slot["device"].lower() == backend.lower(), slot
        result = request("/v1/completions", {"model": "smoke", "prompt": "The capital of France is",
                                             "max_tokens": 8, "stream": False})
        assert result["choices"][0]["text"].strip(), result
        print(models, result["choices"])
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise
