"""Private line protocol. Paths are supplied only by the parent at load time."""
import base64
import io
import json
import os
import sys
import time
import wave
from pathlib import Path
import numpy as np
import openvino as ov

core = ov.Core()
pipe = None
task = None
device = None
vision = False
thinking_family = None
prompt_limit = 0


def send(**fields):
    print("@nexus " + json.dumps(fields, allow_nan=False), flush=True)


def load_progress(stage, completed, total, *, weights=False):
    # One-way notifications. Unlike text chunks they never wait for a reply.
    send(load_progress={"stage": stage, "completed": completed, "total": total, "bytes": weights})


def memory():
    try:
        return core.get_property("NPU", "NPU_DEVICE_ALLOC_MEM_SIZE")
    except Exception:
        return None


def probe():
    result = {}
    for name in core.available_devices:
        d = {"name": core.get_property(name, "FULL_DEVICE_NAME")}
        for prop in ("NPU_DRIVER_VERSION", "NPU_DEVICE_TOTAL_MEM_SIZE", "NPU_DEVICE_ALLOC_MEM_SIZE"):
            if name == "NPU":
                try:
                    d[prop] = core.get_property(name, prop)
                except Exception:
                    pass
        result[name] = d
    return result


def load(q):
    global pipe, task, device, vision, thinking_family, prompt_limit
    task, device = q["task"], q["device"]
    p = Path(q["path"])
    devices = [device]
    if device == "HYBRID" and task not in ("image", "tensor", "detect"):
        raise ValueError("Hybrid requires a supported image pipeline or an IR/ONNX graph")
    if task in ("tensor", "detect"):
        load_progress("Reading graph", 0, 2)
        if p.is_dir():
            p = p / "openvino_model.xml"
        if p.suffix.lower() not in (".xml", ".onnx"):
            raise ValueError("Expected an OpenVINO IR or ONNX model")
        graph = core.read_model(p)
        target = "HETERO:NPU,CPU" if device == "HYBRID" else device
        if task == "detect" and graph.input().partial_shape.is_dynamic:
            graph.reshape([1, 3, 640, 640])
        if task == "tensor" and device == "NPU" and len(graph.inputs) == 1:
            shape = graph.input().partial_shape
            if shape.rank.is_static and len(shape) and shape[0].is_dynamic and all(
                dimension.is_static for dimension in list(shape)[1:]
            ):
                shape[0] = 1
                graph.reshape(shape)
        load_progress("Compiling graph", 1, 2)
        pipe = core.compile_model(graph, target)
        devices = pipe.get_property("EXECUTION_DEVICES")
        if device == "NPU" and not all(d.startswith("NPU") for d in devices):
            raise RuntimeError("Unexpected inference device")
    else:
        import openvino_genai as gen
        if task in ("chat", "vlm"):
            # Gemma 4 E2B needs the per-layer embedding graph even for text-only turns.
            multimodal = (p / "openvino_text_embeddings_per_layer_model.xml").is_file()
            vision = (p / "openvino_vision_embeddings_model.xml").is_file()
            thinking_family = "gemma" if multimodal else None
            if not multimodal and (p / "config.json").is_file():
                config = json.loads((p / "config.json").read_text(encoding="utf-8"))
                if vision and config.get("model_type") == "gemma4_unified":
                    thinking_family = "gemma"
                elif not vision and config.get("model_type") == "qwen3":
                    thinking_family = "qwen3"
            cls = gen.VLMPipeline if task == "vlm" or multimodal or vision else gen.LLMPipeline
            prompt_limit = 1024 if multimodal or vision or task == "vlm" else 512
            opt = {"MAX_PROMPT_LEN": prompt_limit, "MIN_RESPONSE_LEN": 128} if device == "NPU" else {}
            if device == "NPU" and thinking_family:
                opt["MIN_RESPONSE_LEN"] = 1536
            if (device == "NPU" and thinking_family == "gemma" and not multimodal
                    and str(core.get_property("NPU", "DEVICE_ARCHITECTURE")) == "3720"):
                pipe = Gemma3720(p, core)
                vision = False
                thinking_family = None
                return {"task": task, "devices": ["NPU", "CPU"], "allocated": memory(),
                        "device_source": "execution_devices", "projection_graphs": len(pipe.kernels)}
            if device == "NPU" and multimodal:
                # Keep Gemma 4 prefill and decode on the same NPU graph strategy.
                # With the default partitioning, even the first token can be corrupt
                # on Intel AI Boost. Keep the full sliding window and output slice.
                opt.update(NPUW_LLM_GENERATE_HINT="BEST_PERF", NPUW_LLM_PREFILL_HINT="STATIC",
                           NPUW_LLM_OPTIMIZE_FP8="NO", NPUW_ONLINE_PIPELINE="NONE",
                           NPUW_LLM_PROPAGATE_SLICE_UP="NO",
                           NPUW_LLM_ENABLE_SWA_KV_CACHE_SHRINK="NO")
            load_progress("Compiling pipeline", 1, 2)
            pipe = cls(p, device, **opt)
        elif task == "embedding":
            load_progress("Compiling pipeline", 1, 2)
            pipe = gen.TextEmbeddingPipeline(p, device, normalize=True, max_length=128)
        elif task == "whisper":
            load_progress("Compiling pipeline", 1, 2)
            pipe = gen.WhisperPipeline(p, device)
        elif task == "speech":
            load_progress("Compiling pipeline", 1, 2)
            pipe = gen.Text2SpeechPipeline(p, device)
        elif task == "image":
            load_progress("Reading pipeline", 0, 2)
            pipe = gen.Text2ImagePipeline(p)
            devices = ["CPU", "NPU", "CPU"] if device == "HYBRID" else [device]
            if "NPU" in devices:
                pipe.reshape(1, 512, 512, 7.5)
            load_progress("Compiling pipeline", 1, 2)
            pipe.compile(*devices)
        else:
            raise ValueError("Unsupported task")
    result = {"task": task, "devices": devices, "allocated": memory(),
              "device_source": "execution_devices" if task in ("tensor", "detect") else "pipeline_target"}
    if task in ("tensor", "detect"):
        result["inputs"] = [{"name": t.any_name, "shape": str(t.partial_shape), "type": str(t.element_type)} for t in pipe.inputs]
    return result


def decoded(s):
    return base64.b64decode(s.split(",", 1)[-1], validate=True)


def photo(s):
    from PIL import Image
    im = Image.open(io.BytesIO(decoded(s)))
    if im.width * im.height > 25000000:
        raise ValueError("Image is too large")
    return im.convert("RGB")


def detect(q):
    from PIL import Image
    im = photo(q["image"])
    _, _, h, w = pipe.input().shape
    scale = min(w / im.width, h / im.height)
    thumb = im.resize((round(im.width*scale), round(im.height*scale)))
    dx, dy = (w-thumb.width)//2, (h-thumb.height)//2
    frame = Image.new("RGB", (w, h), (114,)*3)
    frame.paste(thumb, (dx, dy))
    inp = np.asarray(frame, dtype=np.float32).transpose(2,0,1)[None] / 255
    pred = pipe([inp])[0][0]
    if pred.ndim != 2 or pred.shape[0] != 84:
        raise ValueError("Expected a YOLOv8 COCO output shaped [1,84,N]")
    names = "person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush".split()
    scores = pred[4:].max(axis=0)
    objects = []
    for i in scores.argsort()[::-1][:1000]:
        if scores[i] < 0.35 or len(objects) >= 100:
            break
        x,y,bw,bh = map(float,pred[:4,i])
        box = [max(0,round((x-bw/2-dx)/scale)), max(0,round((y-bh/2-dy)/scale)), min(im.width,round((x+bw/2-dx)/scale)), min(im.height,round((y+bh/2-dy)/scale))]
        def area(b):
            return max(0,b[2]-b[0])*max(0,b[3]-b[1])
        def overlap(b):
            inter = area([max(box[0],b[0]),max(box[1],b[1]),min(box[2],b[2]),min(box[3],b[3])])
            return inter / max(1, area(box)+area(b)-inter)
        label = names[pred[4:,i].argmax()]
        if area(box) and all(o["label"] != label or overlap(o["box"]) < 0.45 for o in objects):
            objects.append({"label":label, "confidence":float(scores[i]), "box":box})
    return {"objects":objects}


def final_answer(raw, family):
    # Tokenizer special delimiters are removed by the default text streamer.
    if family == "gemma":
        if "<|channel>" in raw and "<channel|>" not in raw:
            return ""
        return raw.rsplit("<channel|>", 1)[-1].split("<turn|>", 1)[0].strip()
    if "</think>" not in raw:
        return ""
    return raw.rsplit("</think>", 1)[-1].split("<|im_end|>", 1)[0].strip()


def reason(history, options):
    import openvino_genai as gen

    class Collector(gen.StreamerBase):
        def __init__(self):
            super().__init__()
            self.ids = []
            self.cancelled = False

        def write(self, tokens):
            self.ids.extend([tokens] if isinstance(tokens, int) else tokens)
            send(chunk="")
            self.cancelled = not json.loads(sys.stdin.readline())["more"]
            return gen.StreamingStatus.STOP if self.cancelled else gen.StreamingStatus.RUNNING

        def end(self):
            pass

    collector = Collector()
    options["streamer"] = collector
    pipe.generate(history, **options)
    if collector.cancelled:
        return {"text": "", "tokens": 0}
    raw = pipe.get_tokenizer().decode(collector.ids, skip_special_tokens=False)
    answer = final_answer(raw, thinking_family)
    if not answer:
        return None
    reached = len(collector.ids) >= options["max_new_tokens"]
    return {"text": answer, "tokens": len(collector.ids),
            "finish_reason": "length" if reached else "stop"}


def fit_history(messages, thinking, has_image):
    # Only shorten the desktop request. Never remove system instructions or the latest turn.
    if device != "NPU" or len(messages) < 3:
        return messages
    tok = pipe.get_tokenizer()
    turns = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if len(turns) < 2:
        return messages
    prefix = messages[:turns[0]]
    limit = prompt_limit - (320 if has_image else 0) - 8
    lo, hi = 0, len(turns) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        candidate = prefix + messages[turns[mid]:]
        template = tok.apply_chat_template(candidate, True, extra_context={"enable_thinking": thinking})
        tokens = tok.encode(template, add_special_tokens=False).input_ids.size
        if tokens <= limit:
            hi = mid
        else:
            lo = mid + 1
    return prefix + messages[turns[lo]:]


def infer(q):
    if "Gemma3720" in globals() and isinstance(pipe, Gemma3720):
        return pipe.reply(q)
    if device != "NPU" or task not in ("chat", "vlm"):
        return generate(q)
    messages = q.get("messages") or []
    if q.get("fit_history"):
        messages = fit_history(messages, bool(q.get("thinking_budget")), bool(q.get("image")))
    while True:
        try:
            return generate({**q, "messages": messages})
        except RuntimeError as exc:
            # Visual embeddings are added by the pipeline after tokenization.
            if "max_prompt_len" not in str(exc).lower():
                raise
            turns = [i for i, m in enumerate(messages) if m["role"] == "user"]
            if not q.get("fit_history") or len(turns) < 2:
                raise ValueError(f"NPU input exceeds {prompt_limit} tokens. Shorten this message or use a smaller image.") from None
            messages = messages[:turns[0]] + messages[turns[1:]]


def generate(q):
    text = q.get("prompt", "")
    if task in ("chat", "vlm"):
        chunks = []
        def stream(token):
            chunks.append(token)
            send(chunk=token)
            return not json.loads(sys.stdin.readline())["more"]
        options = {"max_new_tokens": max(1,min(2048,int(q.get("max_tokens") or 128))), "do_sample":False, "streamer":stream}
        if q.get("image"):
            if not vision:
                raise ValueError("This model does not accept images")
            image = photo(q["image"])
            image.thumbnail((768, 768))
            options["images"] = [ov.Tensor(np.array(image)[None])]
        if task == "chat" or q.get("messages"):
            import openvino_genai as gen
            history = gen.ChatHistory()
            budget = int(q.get("thinking_budget") or 0)
            if thinking_family:
                history.set_extra_context({"enable_thinking": budget > 0})
            for m in q.get("messages") or [{"role": "user", "content": text}]:
                history.append({"role":m["role"],"content":m["content"]})
            if budget and thinking_family:
                result = reason(history, options)
                if result is not None:
                    return result
                # Generate a fresh direct reply, never promote unfinished reasoning to a message.
                retry = infer({**q, "thinking_budget": 0, "max_tokens": 512})
                retry["direct_retry"] = True
                return retry
            text = history
        answer = pipe.generate(text, **options)
        stats = getattr(answer, "perf_metrics", None)
        return {"text":"".join(chunks) or str(answer),"tokens": stats.get_num_generated_tokens() if stats else None}
    if task == "embedding":
        texts = q["input"]
        texts = [texts] if isinstance(texts, str) else texts
        if not 0 < len(texts) <= 128 or not all(isinstance(x,str) for x in texts):
            raise ValueError("Pass one to 128 strings")
        return {"vectors":[list(pipe.embed_query(x)) for x in texts]}
    if task == "detect":
        return detect(q)
    if task == "whisper":
        with wave.open(io.BytesIO(decoded(q["audio"])), "rb") as f:
            if f.getsampwidth()!=2 or not 1 <= f.getnchannels() <= 2 or not 8000 <= f.getframerate() <= 192000:
                raise ValueError("Use 16-bit PCM WAV, mono or stereo")
            samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").reshape(-1,f.getnchannels()).mean(axis=1)/32768
            if f.getframerate()!=16000:
                samples = np.interp(np.arange(0,len(samples),f.getframerate()/16000), np.arange(len(samples)), samples)
        opts = {"task":"transcribe"}
        if q.get("language"):
            opts["language"] = "<|"+q["language"]+"|>"
        return {"text":str(pipe.generate(samples.astype(np.float32).tolist(), **opts)).strip()}
    if task == "speech":
        result = pipe.generate(q["input"])
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setparams((1,2,result.output_sample_rate,0,"NONE","NONE"))
            f.writeframes((np.clip(result.speeches[0].data,-1,1)*32767).astype("<i2").tobytes())
        return {"audio":base64.b64encode(buf.getvalue()).decode()}
    if task == "image":
        from PIL import Image
        buf = io.BytesIO()
        def progress(index, total, _latents):
            # Scheduler evaluations can outnumber requested inference steps.
            send(chunk=f"{index + 1}/{total}")
            return not json.loads(sys.stdin.readline())["more"]
        output = pipe.generate(text, width=512, height=512, num_inference_steps=20,
                               guidance_scale=7.5, callback=progress)
        Image.fromarray(output.data[0]).save(buf,format="PNG")
        return {"image":base64.b64encode(buf.getvalue()).decode()}
    if task == "tensor":
        inputs = {k: np.asarray(q["inputs"][k],dtype=pipe.input(k).element_type.to_dtype()) for k in q["inputs"]}
        return {"outputs":[v.tolist() for v in pipe(inputs).values()]}
    raise ValueError("Load a compatible model first")


for line in sys.stdin:
    try:
        req = json.loads(line)
        start = time.monotonic()
        if req["op"] == "probe":
            send(result=probe())
        elif req["op"] == "load":
            send(result=load(req))
        else:
            out = infer(req["data"])
            out.update(ms=round((time.monotonic()-start)*1000,2),allocated=memory())
            send(result=out)
    except Exception as exc:
        send(error=str(exc)[:1600] or type(exc).__name__)
