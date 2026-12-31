"""Gemma 4 Unified text path for Intel NPU 3720. Only for the pinned OpenVINO graph."""

class Gemma3720:
    def __init__(self, folder, ov_core):
        import hashlib
        import xml.etree.ElementTree as ET
        import openvino_genai as gen

        self.core = ov_core
        self.kernels = {}
        xml = (folder / "openvino_language_model.xml").read_bytes()
        # Tensor IDs (including RoPE frequencies and tied logits) refer to this exact IR.
        if hashlib.sha256(xml).hexdigest() != "da19a8f7b740d9f3fb16a1417b490dc689e67da3e382eee4b5fe2edde6ccf1dc":
            raise ValueError("Use the Nexus catalog version of Gemma 4 12B INT4 on NPU 3720.")
        tree = ET.fromstring(xml)
        layers = {int(n.get("id")): n for n in tree.find("layers")}
        sources = {int(e.get("to-layer")): int(e.get("from-layer"))
                   for e in tree.find("edges") if e.get("to-port") == "1"}
        data = np.memmap(folder / "openvino_language_model.bin", mode="r", dtype="u1")
        if data.size != 6886193364:
            raise ValueError("Incomplete Gemma 4 12B weights")

        def read(i):
            attr = layers[i].find("data")
            dt = np.dtype({"f32": "<f4", "f16": "<f2", "u8": "u1", "u4": "u1"}[attr.get("element_type")])
            return np.frombuffer(data, dtype=dt, count=int(attr.get("size")) // dt.itemsize,
                                 offset=int(attr.get("offset")))

        def unpack(i):
            raw = read(i)
            result = np.empty((raw.size, 2), dtype=np.int8)
            result[:, 0] = raw & 15
            result[:, 1] = raw >> 4
            return result

        # Count the packed projection bytes actually converted, not elapsed time.
        projections = {
            i: int(node.find("data").get("size"))
            for i, node in layers.items()
            if node.get("type") == "Const" and ".language_model.layers." in node.get("name", "")
            and node.get("name").endswith("_openvino_orig_weight")
        }
        total = sum(projections.values())
        if not total:
            raise ValueError("Missing Gemma projection weights")
        done = 0
        load_progress("Loading tokenizer", 0, total, weights=True)
        self.tokenizer = gen.Tokenizer(folder)
        self.frequency = [read(53), read(1392)]
        self.final = read(11389)
        self.emb = read(11391).reshape(262144, 3840)
        self.zero = read(11393).astype(np.float32)
        self.factor = read(11396).astype(np.float32)
        self.blocks = [{} for _ in range(48)]
        # Compile and verify a real NPU request before expanding the weights.
        load_progress("Compiling NPU kernel", 0, total, weights=True)
        self.matmul(np.ones((1, 3840), np.float32), np.ones((512, 3840), np.int8))
        load_progress("Preparing weights", 0, total, weights=True)
        for i, node in layers.items():
            name = node.get("name")
            if ".language_model.layers." not in name:
                continue
            index = int(name.split("layers.")[1].split(".")[0].split("/")[0])
            block = self.blocks[index]
            if node.get("type") == "Multiply" and name.endswith("norm/aten::mul/Multiply_1"):
                block[name.split("/")[0].split(".")[-1]] = read(sources[i])
            elif node.get("type") == "Multiply" and name.endswith("/aten::mul_/Multiply"):
                block["ratio"] = read(sources[i])
            elif i in projections:
                # NPU37XX cannot lower grouped asymmetric u4 DynamicDequantize.
                # Requantize one projection at a time in RAM, never change catalog files.
                rows, groups, width = map(int, node.find("data").get("shape").split(","))
                weight = unpack(i).reshape(rows, groups, width)
                weight -= unpack(i + 2).reshape(rows, groups, 1)
                a = weight.astype(np.float32)
                a *= read(i + 5).reshape(rows, groups, 1)
                a = a.reshape(rows, -1)
                scale = np.maximum(np.max(np.abs(a), axis=1) / 127., 6.e-8).astype(np.float16)
                a /= scale[:, None]
                np.rint(a, out=a)
                np.clip(a, -127, 127, out=a)
                block[name.split(".")[-2]] = (a.astype(np.int8), scale.astype(np.float32))
                del a, weight
                done += projections[i]
                load_progress("Preparing weights" if done < total else "Finalizing",
                              done, total, weights=True)

    def matmul(self, x, weight):
        # Reuse one NPU graph per shape. Per-row scaling keeps FP16 inputs and sums in range.
        batch, width = x.shape
        n = 1 if batch == 1 else 64
        key = (n, width, weight.shape[0])
        if key not in self.kernels:
            ops = ov.opset13
            a = ops.parameter([n, width], np.float16)
            w = ops.parameter(list(weight.shape), np.int8)
            y = ops.matmul(a, ops.convert(w, np.float16), False, True)
            compiled = self.core.compile_model(ov.Model([y], [a, w]), "NPU")
            devices = compiled.get_property("EXECUTION_DEVICES")
            if not devices or not all(d.startswith("NPU") for d in devices):
                raise RuntimeError("Gemma projection did not compile for NPU")
            self.kernels[key] = compiled.create_infer_request()
        scale = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-15)
        padded = np.zeros((n, width), np.float16)
        padded[:batch] = x / scale
        out = self.kernels[key].infer([padded, weight], share_inputs=True)[0]
        return out[:batch].astype(np.float32) * scale

    def forward(self, ids, cache, offset):
        def linear(x, pair):
            return self.matmul(x, pair[0]) * pair[1]

        def norm(x):
            return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1.e-6)

        def rotate(x):
            left, right = np.split(x, 2, axis=-1)
            return np.concatenate((left*c - right*s, right*c + left*s), axis=-1)

        b = len(ids)
        x = (self.emb[ids].astype(np.float32) - self.zero[ids, None]) * self.factor[ids, None] * 62.
        positions = np.arange(offset, offset+b)
        mask = np.arange(offset+b)[None, None, :] > positions[:, None, None]
        angles = []
        for freq in self.frequency:
            angle = positions.astype(np.float32)[:, None, None] * freq
            angles.append((np.cos(angle), np.sin(angle)))
        for i, layer in enumerate(self.blocks):
            full = i % 6 == 5
            dim = 512 if full else 256
            c, s = angles[full]
            z = norm(x) * layer["input_layernorm"]
            q = linear(z, layer["q_proj"]).reshape(b, 16, dim)
            k = linear(z, layer["k_proj"]).reshape(b, -1, dim)
            v = k if full else linear(z, layer["v_proj"]).reshape(b, -1, dim)
            q = rotate(norm(q) * layer.get("q_norm", 1.))
            k = rotate(norm(k) * layer["k_norm"])
            v = norm(v)
            if offset:
                pk, pv = cache[i]
                k = np.concatenate((pk, k))
                v = np.concatenate((pv, v))
            cache[i] = k, v
            group = 16 // k.shape[1]
            scores = np.einsum("bhd,thd->bht", q, np.repeat(k, group, axis=1))
            scores = np.where(mask, -np.inf, scores)
            att = np.exp(scores - scores.max(axis=-1, keepdims=True))
            att /= att.sum(axis=-1, keepdims=True)
            a = np.einsum("bht,thd->bhd", att, np.repeat(v, group, axis=1))
            x += norm(linear(a.reshape(b, -1), layer["o_proj"])) * layer["post_attention_layernorm"]
            z = norm(x) * layer["pre_feedforward_layernorm"]
            gate = linear(z, layer["gate_proj"])
            up = linear(z, layer["up_proj"])
            act = .5 * gate * (1. + np.tanh(.79788456 * gate * (1. + .044715 * gate * gate)))
            x += norm(linear(act * up, layer["down_proj"])) * layer["post_feedforward_layernorm"]
            x *= layer.get("ratio", 1.)
        x = norm(x[-1:]) * self.final
        raw = np.concatenate([self.matmul(x, (w - 128).view(np.int8)).ravel() for w in np.split(self.emb, 32)])
        logits = (raw + (128 - self.zero) * x.sum()) * self.factor
        if not np.isfinite(logits).all():
            raise RuntimeError("Invalid Gemma NPU logits")
        logits[[258883, 258882]] = -np.inf
        return int(logits.argmax())

    def reply(self, q):
        if q.get("image") or q.get("thinking_budget"):
            raise ValueError("Gemma 4 12B on NPU 3720 supports direct text replies only.")
        messages = q.get("messages") or [{"role":"user", "content":q.get("prompt", "")}]
        def encode(turns):
            text = "<bos>"
            for m in turns:
                role = "model" if m["role"] == "assistant" else m["role"]
                text += "<|turn>" + role + "\n" + m["content"].strip() + "<turn|>\n"
            text += "<|turn>model\n<|channel>thought\n<channel|>"
            return self.tokenizer.encode(text, add_special_tokens=False).input_ids.data.ravel().tolist()
        ids = encode(messages)
        if q.get("fit_history"):
            turns = [i for i, m in enumerate(messages) if m["role"] == "user"]
            for start in turns[1:]:
                if len(ids) <= 960:
                    break
                ids = encode(messages[:turns[0]] + messages[start:])
        if len(ids) >= 1024:
            raise ValueError("Gemma 4 12B NPU supports 1024 tokens. Shorten this message.")
        cache, output, text = {}, [], ""
        limit = max(1, min(1024 - len(ids), int(q.get("max_tokens") or 128)))
        for start in range(0, len(ids), 64):
            token = self.forward(ids[start:start+64], cache, start)
        for i in range(limit):
            if token in (1, 106, 50):
                break
            output.append(token)
            decoded = self.tokenizer.decode(output)
            if not decoded.endswith("\ufffd"):
                send(chunk=decoded[len(text):])
                text = decoded
                if not json.loads(sys.stdin.readline())["more"]:
                    break
            if i + 1 < limit:
                token = self.forward([token], cache, len(ids) + i)
        return {"text": text, "tokens": len(output), "finish_reason":"length" if len(output)==limit else "stop"}
