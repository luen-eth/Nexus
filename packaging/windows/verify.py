"""Test a packaged Windows binary with public fixtures, two SDKs and temporary keys.

Run with CPython, openai, ollama and requests. See docs/windows.md for fixtures.
"""
import argparse
import base64
import concurrent.futures
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import tempfile
import time

import ollama
import openai
import requests

parser = argparse.ArgumentParser()
parser.add_argument("executable", type=Path)
parser.add_argument("models", type=Path)
parser.add_argument("--docker", action="store_true")
parser.add_argument("--idle", action="store_true")
parser.add_argument("--extended", action="store_true")
args = parser.parse_args()
exe = args.executable.resolve(strict=True)
root = args.models.resolve(strict=True)
temp = tempfile.TemporaryDirectory()
home = Path(temp.name)
env = dict(os.environ, NEXUS_HOME=str(home), NEXUS_API_KEY=secrets.token_hex(24),
           NEXUS_ADMIN_KEY=secrets.token_hex(24))
env.pop("NEXUS_PYTHON", None)
user = {"Authorization": "Bearer " + env["NEXUS_API_KEY"]}
admin = {"Authorization": "Bearer " + env["NEXUS_ADMIN_KEY"]}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


port, tls_port = free_port(), free_port()
url = f"http://127.0.0.1:{port}"
tls = f"https://127.0.0.1:{tls_port}"
cert = home / "tls" / "127.0.0.1" / "certificate.pem"
client = openai.OpenAI(base_url=url + "/v1", api_key=env["NEXUS_API_KEY"], timeout=300, max_retries=0)
ol = ollama.Client(host=url, headers=user, timeout=300)


def cli(*args):
    return subprocess.run([exe, *args], env=env, check=True, capture_output=True, timeout=300).stdout


def start(*options):
    p = subprocess.Popen([exe, "serve", "--port", str(port), *options], env=env)
    try:
        for _ in range(200):
            assert p.poll() is None, "Server failed to start"
            try:
                if requests.get(url + "/health", headers=user, timeout=2).ok:
                    return p
            except requests.ConnectionError:
                time.sleep(0.2)
        raise TimeoutError("Server unavailable")
    except BaseException:
        p.kill()
        p.wait()
        raise


def manage(model, action="load", status=200, headers=admin):
    r = requests.post(url + "/v1/model/" + action, json={"model": model}, headers=headers, timeout=300)
    assert r.status_code == status, r.text[:500]
    if status == 200:
        print(model, action, r.json()["device"], r.json()["load_ms"], "ms", flush=True)
    return r.json()


def check_tls():
    assert requests.get(tls + "/health", headers=user, verify=str(cert), timeout=5).ok
    assert requests.get(tls + "/health", headers={"X-Api-Key": "invalid"},
                        verify=str(cert), timeout=5).status_code == 401
    try:
        assert not requests.get(tls.replace("https", "http") + "/health", headers=user, timeout=3).ok
    except requests.RequestException:
        pass


def fixtures():
    yield "bge", "bge-base-en-v1.5-int8-ov", "Auto", "embedding"
    yield "lfm", "LFM2.5-1.2B-Instruct-int4-gq-ov", "NPU", "chat"
    yield "asr", "whisper-base-fp16-ov", "NPU", "whisper"
    yield "yolo", "yolov8n.onnx", "NPU", "detect"
    yield "mixed", "yolov8n.onnx", "Hybrid", "detect"
    for backend in ("CPU", "CUDA", "NPU"):
        yield backend.lower(), "SmolLM2.gguf", backend, "chat"
    if args.extended:
        yield "vit", "vit_tiny_cls-int8-ov/vit_tiny_cls.xml", "CPU", "tensor"
        yield "speech", "speech-t5-tts-ov", "Auto", "speech"
        yield "vlm", "Qwen3-VL-2B-Instruct-int4-ov", "CPU", "vlm"
        yield "image", "stable-diffusion-v1-5-int8-ov", "CPU", "image"


print(json.loads(cli("probe")))
for model, path, mode, task in fixtures():
    cli("register", "--id", model, "--model", root / path, "--backend", mode,
        "--idle", "5" if model == "bge" else "15", "--task", task)

# Docker must work while LAN is off.
process = start()
try:
    assert requests.get(url + "/health", timeout=3).status_code == 401
    for action in ["load", "reload", "unload"]:
        manage("bge", action, 403, user)
    assert manage("bge")["device"] == "NPU"
    if args.docker:
        subprocess.run(["docker", "run", "--rm", "-e", "NEXUS_API_KEY", "curlimages/curl:latest",
                        "sh", "-c", 'curl -fsS --max-time 15 -H "Authorization: Bearer $NEXUS_API_KEY" '
                        f"http://host.docker.internal:{port}/v1/models | grep -q bge"],
                       env=env, check=True, timeout=90)
    assert len(client.embeddings.create(model="bge", input="hello").data[0].embedding) == 768
    manage("bge", "reload")
    manage("npu", status=422)
    assert len(ol.embed(model="bge", input=["hello", "world"]).embeddings) == 2
    for model in ("cpu", "cuda"):
        assert manage(model)["device"] == model.upper()
        text = client.completions.create(model=model, prompt="The capital of France is", max_tokens=8)
        assert "Paris" in text.choices[0].text
        manage(model, "unload")
    image = base64.b64encode((root / "bus.jpg").read_bytes()).decode()
    for model in ("yolo", "mixed"):
        manage(model)
        objects = requests.post(url + "/v1/vision/detect", headers=user, timeout=60,
                                json={"model": model, "image": image}).json()["objects"]
        assert "bus" in {o["label"] for o in objects}
        manage(model, "unload")
    manage("asr")
    assert "country" in client.audio.transcriptions.create(model="asr", file=root / "jfk.wav").text
    manage("asr", "unload")
    manage("lfm")
    assert {"bge", "lfm"} == {m.id for m in client.models.list()}
    assert {"bge", "lfm"} == {m.model for m in ol.list().models}
    assert {"bge", "lfm"} == {m.model for m in ol.ps().models}
    msg = [{"role": "user", "content": "What is 2+2?"}]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        result = pool.submit(ol.chat, model="lfm", messages=msg)
        assert len(ol.embed(model="bge", input="parallel").embeddings[0]) == 768
        assert "4" in result.result().message.content
    assert "4" in "".join(p.response for p in ol.generate(model="lfm", prompt="What is 2+2?", stream=True))
    if args.idle:
        for _ in range(65):
            time.sleep(5)
            states = {m.id: m.state for m in client.models.list()}
            if states["bge"] == "Sleeping":
                break
        assert states == {"bge": "Sleeping", "lfm": "Ready"}
        assert len(ol.embed(model="bge", input="wake").embeddings[0]) == 768
    manage("bge", "unload")
    assert requests.post(url + "/api/embed", headers=user, timeout=5,
                         json={"model": "bge", "input": "test"}).status_code == 409
    stream = client.chat.completions.create(model="lfm", messages=msg, stream=True)
    assert "4" in "".join(p.choices[0].delta.content or "" for p in stream)
    manage("lfm", "unload")
    if args.extended:
        # Admin can start an unloaded model by ID. Ordinary keys keep their loaded-only scope.
        data = {"model": "vit", "inputs": {"image": [[[[0] * 224] * 224] * 3]}}
        assert requests.post(url + "/v1/infer", headers=user, json=data, timeout=10).status_code == 409
        tensor = requests.post(url + "/v1/infer", headers=admin, json=data, timeout=60)
        tensor.raise_for_status()
        assert len(tensor.json()["outputs"][0][0]) == 1000
        manage("vit", "unload")
        manage("speech")
        speech = client.audio.speech.create(model="speech", voice="alloy", input="Hello from Nexus.", response_format="wav")
        assert speech.content.startswith(b"RIFF") and len(speech.content) > 1000
        manage("speech", "unload")
        manage("vlm")
        content = [{"type": "text", "text": "Which vehicle is in the image?"},
                   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}}]
        reply = client.chat.completions.create(model="vlm", messages=[{"role": "user", "content": content}], max_tokens=28)
        assert "bus" in reply.choices[0].message.content.lower()
        manage("vlm", "unload")
        manage("image")
        png = client.images.generate(model="image", prompt="A red apple on a table", response_format="b64_json")
        assert base64.b64decode(png.data[0].b64_json).startswith(b"\x89PNG")
        manage("image", "unload")
finally:
    process.terminate()
    process.wait(timeout=15)

for options in [[], ["--cert", cert, "--key", cert.parent / "private-key.pem"]]:
    process = start("--lan", f"127.0.0.1:{tls_port}", *options)
    try:
        check_tls()
    finally:
        process.terminate()
        process.wait(timeout=15)
print("Windows package verification passed")
temp.cleanup()
