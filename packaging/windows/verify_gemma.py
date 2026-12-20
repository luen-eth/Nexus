"""Regression test for Gemma 4 E2B OpenVINO chat on an Intel NPU, using a temporary Nexus profile."""
import os
import json
import subprocess
import socket
import sys
import tempfile
import time
from pathlib import Path

import requests

exe, model = (Path(p).resolve(strict=True) for p in sys.argv[1:])
with tempfile.TemporaryDirectory() as profile:
    env = dict(os.environ, NEXUS_HOME=profile)
    env.pop("NEXUS_API_KEY", None)
    env.pop("NEXUS_PYTHON", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    subprocess.run([exe,"register","--model",model,"--task","chat","--backend","NPU","--id","gemma"],
                   env=env, capture_output=True, check=True)
    env["NEXUS_ADMIN_KEY"] = os.urandom(32).hex()
    server = subprocess.Popen([exe,"serve","--port",str(port)], env=env)
    try:
        for _ in range(100):
            assert server.poll() is None
            try:
                assert requests.get(url+"/health",timeout=2).status_code == 200
                break
            except requests.ConnectionError:
                time.sleep(.1)
        load = url+"/v1/model/load"
        assert requests.post(load,json={"model":"gemma"},timeout=5).status_code == 403
        r = requests.post(load,headers={"x-api-key":env["NEXUS_ADMIN_KEY"]},
                          json={"model":"gemma"},timeout=300)
        assert r.ok and r.json()["device"]=="NPU", r.text[:300]
        system = "Sen bir sesli asistansın. Soruyu kısa ve doğru bir Türkçe cümleyle cevapla. Bilmiyorsan bilmiyorum de."
        previous = []
        for question, keywords in [
            ("Sen'a nasılsın?", ("yapay", "iyi", "model")),
            ("Ne yapıyorsun?", ("yardım", "yanıt", "cevap", "görev")),
            ("Sen şu an adını ne yapıyorsun?", ("gemma","model","yapay")),
            ("Türkiye'nin başkenti neresidir?", ("ankara",)),
            ("What is the capital of France?", ("paris",)),
        ]:
            user = {"role":"user","content":question}
            messages = [{"role":"system","content":system}, *previous, user]
            r = requests.post(url+"/v1/chat/completions",
                              json={"model":"gemma","messages":messages,"max_tokens":80},timeout=180)
            assert r.ok, r.text[:200]
            reply = r.json()["choices"][0]["message"]
            text = reply["content"]
            print(question, text, flush=True)
            assert any(k in text.lower() for k in keywords), text
            previous = [user, reply] if question in ("Sen'a nasılsın?", "Ne yapıyorsun?") else []
        info=requests.get(url+"/v1/models",timeout=5).json()["data"][0]
        assert info["device"]=="NPU" and info["requests"]==5
        print("NPU allocated bytes", info["npu_allocated_bytes"])
    finally:
        server.terminate()
        server.wait(timeout=15)
