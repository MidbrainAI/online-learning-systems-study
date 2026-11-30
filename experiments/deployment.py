#!/usr/bin/env python3
"""Fixed-workload serial serving/update experiment; trusted private HTTP peer."""
import argparse
from contextlib import nullcontext
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import time
import uuid
from urllib.parse import urlsplit

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
import transformers
import peft
from transformers import DynamicCache
import pilot

REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
LIMIT = 64 * 1024 * 1024
ARMS = ("local_replay", "local_reuse", "separate")


def pack(value):
    stream = io.BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def unpack(data):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def digest(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def mkdir(path):
    path.mkdir(parents=True, exist_ok=False)
    fsync_dir(path.parent)


def atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fsync_dir(path.parent)


def json_save(path, obj):
    atomic(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def append_log(root, obj):
    with (root / "tokens.jsonl").open("ab") as f:
        f.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    fsync_dir(root)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Engine:
    def __init__(self, a):
        self.a = a
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(a.threads)
        if not a.smoke and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("CUDA with BF16 required (or --smoke)")
        self.device = torch.device("cpu" if a.smoke else "cuda")
        if getattr(a, "decode_backend", "dynamic") == "graph" and self.device.type != "cuda":
            raise RuntimeError("graph decode backend requires CUDA; CPU unsupported, no fallback")
        self.model = pilot.build_model(a, torch.float32 if a.smoke else torch.bfloat16,
                                       self.device)
        self.base = self.model.get_base_model()
        self.initial = pilot.initial_state(self.model)
        self.decoders = {}
        self.decoder_preparations = []
        self.reset()

    def reset(self):
        self.optimizer = pilot.reset(self.model, self.initial, self.a)
        torch.manual_seed(self.a.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.a.seed)
        self.version = 0
        self.loss = torch.tensor(0.)

    def identity(self):
        return {"model": self.a.model, "revision": self.a.revision,
                "smoke": self.a.smoke, "seed": self.a.seed, "lr": self.a.lr,
                "rank": self.a.rank, "attention": self.a.attn_implementation,
                "torch": str(torch.__version__), "transformers": transformers.__version__,
                "peft": peft.__version__, "initial_adapter_sha256": digest(self.initial),
                "backbone_dtype": str(next(self.base.parameters()).dtype),
                "threads": self.a.threads}

    def metadata(self):
        return {"identity": self.identity(), "gpu": torch.cuda.get_device_name()
                if self.device.type == "cuda" else "cpu", "cuda": torch.version.cuda,
                "decode_backend": getattr(self.a, "decode_backend", "dynamic"),
                "decoder_preparations": self.decoder_preparations,
                "adapter_parameters": sum(p.numel() for p in pilot.parameters(self.model).values())}

    def backbone(self, ids):
        # Identical prompt forward, including use_cache, in every training path.
        return self.base.model(input_ids=ids, use_cache=True, return_dict=True)

    def prepare_decoder(self, ids, decode):
        """Untimed allocation/capture only; serving never captures lazily."""
        if getattr(self.a, "decode_backend", "dynamic") == "dynamic":
            return
        if self.device.type != "cuda":
            raise RuntimeError("graph decode backend requires CUDA; CPU unsupported, no fallback")
        key = (ids.shape[1], decode)
        if key in self.decoders:
            return
        from fast_decode import FastDecoder
        synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            prefill = self.backbone(ids)
            scores = self.base.lm_head(prefill.last_hidden_state[:, -1:, :]).float()
            token = scores.argmax(-1)
            dtype = prefill.last_hidden_state.dtype
            decoder = FastDecoder(self.base, key[0] + decode, self.device, dtype)
            decoder.prepare(prefill.past_key_values, token, key[0], first_logits=scores)
            synchronize()
            capture_start = time.perf_counter()
            decoder.capture()
            synchronize()
            capture_end = time.perf_counter()
        # capture invalidates preparation; every serve must copy fresh KV/tokens.
        decoder.first_logits = None
        self.decoders[key] = decoder
        self.decoder_preparations.append({"length": key[0], "decode": decode,
            "cache_capacity": decoder.capacity, "backend": "graph", "timed": False,
            "prepare_capture_seconds": capture_end-start,
            "prepare_seconds": capture_start-start, "capture_seconds": capture_end-capture_start})

    def serve(self, ids, decode, reuse, forced=None):
        backend = getattr(self.a, "decode_backend", "dynamic")
        if backend == "graph":
            if self.device.type != "cuda":
                raise RuntimeError("graph decode backend requires CUDA; CPU unsupported, no fallback")
            if (ids.shape[1], decode) not in self.decoders:
                raise RuntimeError("prepare_decoder must capture this shape outside request timing")
        with nullcontext() if reuse else torch.no_grad():
            prefill = self.backbone(ids)
        # Host clock: CPU completion, CUDA forward-return/submission boundary.
        # Do not add a prefill synchronization that changes the serving path.
        graph_created_at = time.perf_counter() if reuse else None
        hidden = prefill.last_hidden_state if reuse else None
        if backend == "graph":
            with torch.no_grad():
                first_logits = self.base.lm_head(prefill.last_hidden_state[:, -1:, :].detach()).float()
                forced_gpu = None if forced is None else forced.to(self.device, dtype=torch.long)
                first_token = first_logits.argmax(-1) if forced_gpu is None else forced_gpu[:, :1]
                decoder = self.decoders[(ids.shape[1], decode)]
                audit = self.a.audit_mode == "full"
                # Copies detached KV into private static storage; original prefill
                # cache/graph remains intact for reuse backward after release.
                decoder.prepare(prefill.past_key_values, first_token, ids.shape[1],
                                first_logits=first_logits if audit else None)
                del prefill
                if getattr(self.a, "raw_text", False):
                    self.decode_live_bytes = torch.cuda.memory_allocated(self.device)
                tokens, scores = decoder.run(decode, forced_tokens=forced_gpu,
                                             use_graph=True, audit_logits=audit)
                response = tokens.cpu()  # Same host-visible response boundary.
                decoder.first_logits = None
            return hidden, response, scores, graph_created_at
        with torch.no_grad():
            legacy = prefill.past_key_values.to_legacy_cache()
            cache = DynamicCache.from_legacy_cache(tuple(
                tuple(t.detach() for t in layer) for layer in legacy))
            last = prefill.last_hidden_state[:, -1:, :].detach()
            del legacy, prefill
            logits, tokens = [], []
            for k in range(decode):
                scores = self.base.lm_head(last).float()
                token = scores.argmax(-1) if forced is None else forced[:, k:k+1].to(self.device)
                if self.a.audit_mode == "full":
                    logits.append(scores.detach())
                tokens.append(token)
                if k + 1 < decode:
                    out = self.base.model(input_ids=token, past_key_values=cache,
                                          use_cache=True, return_dict=True)
                    cache = out.past_key_values
                    last = out.last_hidden_state
            # Host-visible response boundary. The graph remains alive only in reuse.
            response = torch.cat(tokens, dim=1).cpu()
            scores = torch.cat(logits, dim=1) if logits else None
        return hidden, response, scores, graph_created_at

    def train(self, ids, hidden=None):
        self.optimizer.zero_grad(set_to_none=True)
        if hidden is None:
            hidden = self.backbone(ids).last_hidden_state
        logits = self.base.lm_head(hidden[:, :-1, :]).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        loss.backward()
        self.optimizer.step()
        self.loss = loss.detach()
        self.version += 1

    def adapter(self):
        return pilot.initial_state(self.model)

    def audit(self):
        state = {"adapter/" + n: v for n, v in self.adapter().items()}
        for name, p in pilot.parameters(self.model).items():
            for key, v in self.optimizer.state[p].items():
                state["optimizer/" + name + "/" + key] = v.detach().cpu().clone()
        state["loss"] = self.loss.detach().cpu().clone()
        return state

    def checkpoint(self, root):
        state = {"adapter": self.adapter(), "optimizer": self.optimizer.state_dict(),
                 "log_index": self.version, "rng_cpu": torch.get_rng_state(),
                  "rng_cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                  "decode_backend": getattr(self.a, "decode_backend", "dynamic"),
                 "identity": self.identity(), "loss": self.loss.detach().cpu()}
        data = pack(state)
        atomic(root / f"checkpoint-{self.version:04d}.pt", data)
        return len(data)

    def apply(self, adapter):
        expected = pilot.parameters(self.model)
        if adapter.keys() != expected.keys():
            raise ValueError("adapter keys differ")
        with torch.no_grad():
            for name, p in expected.items():
                v = adapter[name]
                if v.shape != p.shape or v.dtype != p.dtype or not torch.isfinite(v).all():
                    raise ValueError("invalid adapter tensor")
                p.copy_(v)


class Peer:
    def __init__(self, url, timeout):
        u = urlsplit(url)
        if u.scheme != "http" or not u.hostname or u.path not in ("", "/"):
            raise ValueError("peer must be http://HOST:PORT")
        self.conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)

    def call(self, route, obj=None):
        body = pack({} if obj is None else obj)
        if len(body) > LIMIT:
            raise ValueError("request exceeds 64 MiB")
        start = time.perf_counter()
        self.conn.request("POST", route, body, {"Content-Type": "application/octet-stream"})
        response = self.conn.getresponse()
        data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise ValueError("response exceeds 64 MiB")
        if response.status != 200:
            raise RuntimeError(f"peer {response.status}: {data.decode(errors='replace')}")
        result = unpack(data)
        return result, {"request_bytes": len(body), "response_bytes": len(data),
                        "rpc_seconds": time.perf_counter() - start}


def server(a):
    engine = Engine(a)
    text_pipeline = None
    if a.raw_text:
        from text_pipeline import TextPipeline
        text_pipeline = TextPipeline(a, engine.device)
    root = Path(a.root)
    root.mkdir(parents=True, exist_ok=True)
    fsync_dir(root.parent)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(a.timeout)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "-1"))
                if not 0 <= length <= LIMIT or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Content-Length required, maximum 64 MiB")
                data = self.rfile.read(length)
                if len(data) != length:
                    raise ValueError("truncated body")
                obj = unpack(data)
                result = self.dispatch(self.path, obj)
                body = pack(result)
                if len(body) > LIMIT:
                    raise ValueError("response exceeds 64 MiB")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except Exception as exc:
                # No retry after an ambiguous update; caller must inspect durable pair.
                body = str(exc).encode()
                self.send_response(400)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

        def dispatch(self, route, obj):
            if route == "/health":
                return {**engine.metadata(), **({"raw_text": True} if text_pipeline else {})}
            if route == "/shutdown":
                self.server.stopping = True
                self.close_connection = True
                return {"shutdown": True}
            if route == "/reset":
                run = obj["run"]
                if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run):
                    raise ValueError("invalid run identifier")
                if obj["identity"] != engine.identity():
                    raise ValueError("peer identity mismatch")
                directory = root / run
                mkdir(directory)
                engine.reset()
                self.server.run, self.server.directory = run, directory
                engine.checkpoint(directory)
                return {"version": 0, "digest": digest(engine.initial)}
            if obj.get("run") != getattr(self.server, "run", None) or not obj.get("run"):
                raise ValueError("reset/run required")
            if route == "/state":
                if obj["version"] != engine.version:
                    raise ValueError("audit version mismatch")
                return {"version": engine.version, "state": engine.audit()}
            if route == "/response" and a.raw_response:
                from raw_response import train_record
                if obj["index"] != engine.version + 1 or not text_pipeline:
                    raise ValueError("out-of-order raw response")
                return train_record(engine, text_pipeline, self.server.directory, obj)
            if route == "/distill" and a.distill:
                from distill_cost import offline_train
                if engine.version or not text_pipeline:
                    raise ValueError("distillation requires a freshly reset text trainer")
                return offline_train(engine, text_pipeline, self.server.directory, obj)
            if route != "/train":
                raise ValueError("unknown route")
            if obj["index"] != engine.version + 1:
                raise ValueError("out-of-order update")
            if text_pipeline:
                return text_pipeline.train_received(engine, self.server.directory, obj)
            ids = obj["tokens"]
            if (not isinstance(ids, torch.Tensor) or ids.dtype != torch.int32 or
                    ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= 4096 or
                    ids.min() < 0 or ids.max() >= engine.model.config.vocab_size):
                raise ValueError("invalid token tensor")
            append_log(self.server.directory, {"index": obj["index"], "tokens": ids.tolist()[0]})
            engine.train(ids.to(engine.device, dtype=torch.long))
            engine.checkpoint(self.server.directory)
            adapter = engine.adapter()
            return {"version": engine.version, "adapter": adapter, "digest": digest(adapter),
                    "checkpoint": f"checkpoint-{engine.version:04d}.pt"}

    httpd = HTTPServer((a.host, a.port), Handler)  # Deliberately one serial executor.
    httpd.timeout = 1
    httpd.stopping = False
    print(json.dumps({"listening": [a.host, a.port], **engine.metadata()}), flush=True)
    try:
        while not httpd.stopping:
            httpd.handle_request()
    finally:
        httpd.server_close()


def compare(reference, actual):
    if reference.keys() != actual.keys():
        raise ValueError("audit tensor keys differ")
    records = {}
    for name, x in reference.items():
        y = actual[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"audit shape/dtype mismatch: {name}")
        finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        difference = (x.double() - y.double()).abs()
        records[name] = {"max_abs_diff": float(difference.max()) if finite else None,
                         "reference_max_abs": float(x.abs().max()) if finite else None,
                         "passed": finite and torch.equal(x, y), "atol": 0, "rtol": 0}
    return {"passed": all(v["passed"] for v in records.values()), "tensors": records}


def request(engine, peer, run, directory, ids, index, arm, delay, decode, forced):
    if engine.a.raw_text:
        from text_pipeline import request_text
        return request_text(engine, peer, run, directory, ids, index, arm, decode, forced)
    if engine.version != index - 1:
        raise ValueError("serving snapshot version mismatch")
    synchronize()
    wall_start = time.time()
    start = time.perf_counter()
    append_log(directory, {"index": index, "tokens": ids.cpu().tolist()[0]})
    held_version = engine.version
    hidden, output, logits, graph_created_at = engine.serve(
        ids, decode, arm == "local_reuse", forced)
    synchronize()
    response_at = time.perf_counter()
    ready_at = response_at + delay
    time.sleep(max(0., ready_at - time.perf_counter()))
    submit_at = time.perf_counter()
    release_version = engine.version
    if release_version != held_version or release_version != index - 1:
        # Recompute at a different version would violate the serial snapshot
        # contract, so discard and abort rather than silently train new weights.
        hidden = None
        raise ValueError(f"stale serving snapshot at release: held={held_version}, current={release_version}")
    reuse_requested = arm == "local_reuse"
    graph_age = submit_at - graph_created_at if reuse_requested else None
    ttl = engine.a.reuse_ttl_seconds
    expired = reuse_requested and ttl is not None and graph_age > ttl
    retained_lifetime = None
    if expired:
        hidden = None  # Release the only live prompt graph before recomputation.
        retained_lifetime = time.perf_counter() - graph_created_at
    transfer = {}
    if arm == "separate":
        result, transfer = peer.call("/train", {"run": run, "index": index,
                                               "tokens": ids.cpu().to(torch.int32)})
        if result["version"] != index or digest(result["adapter"]) != result["digest"]:
            raise ValueError("invalid publication version/digest")
        engine.apply(result["adapter"])
        engine.version = index
        synchronize()
        json_save(directory / "manifest.json", {"run": run, "version": index,
                  "log_index": index, "adapter_sha256": result["digest"],
                  "trainer_checkpoint": result["checkpoint"]})
    else:
        engine.train(ids, hidden)
        hidden = None
        if reuse_requested and not expired:
            retained_lifetime = time.perf_counter() - graph_created_at
        engine.checkpoint(directory)
    synchronize()
    end = time.perf_counter()
    # Outside request interval; preceding steps' bookkeeping remains in arm wall.
    del hidden
    return {"index": index, "served_version": index-1, "published_version": engine.version,
            "decode_backend": getattr(engine.a, "decode_backend", "dynamic"),
            "held_version": held_version, "release_version": release_version,
            "reuse_version_valid": True if reuse_requested else None,
            "reuse_requested": reuse_requested, "reuse_selected": reuse_requested and not expired,
            "reuse_expired": expired, "reuse_recomputed": expired,
            "prompt_recomputed": not reuse_requested or expired,
            "reuse_ttl_seconds": ttl, "graph_age_at_release_seconds": graph_age,
            "graph_created_after_request_start_seconds": graph_created_at-start if reuse_requested else None,
            "retained_lifetime_seconds": retained_lifetime,
            "start_unix_seconds": wall_start, "total_seconds": end-start,
            "response_seconds": response_at-start, "feedback_wait_seconds": submit_at-response_at,
            "release_delay_seconds": delay, "release_wait_seconds": submit_at-response_at,
            "update_publish_seconds": end-submit_at, "submit_after_ready_seconds": submit_at-ready_at,
            "submit_after_release_seconds": submit_at-ready_at,
            "output_sha256": digest({"tokens": output}), "output_tokens": output.tolist()[0],
            **transfer}, output, logits, end


def client(a):
    driver_start = time.perf_counter()
    root = Path(a.output)
    mkdir(root)
    engine = Engine(a)
    peer = Peer(a.peer, a.timeout) if "separate" in a.arms else None
    remote = peer.call("/health")[0] if peer else None
    if peer and remote["identity"] != engine.identity():
        raise ValueError("peer model/optimizer/software identity mismatch")
    if peer and bool(remote.get("raw_text")) != a.raw_text:
        raise ValueError("client and trainer input pipelines differ")
    if a.raw_text:
        from text_pipeline import TextPipeline, load_prompts
        engine.text_pipeline = TextPipeline(a, engine.device)
        text_prompts = load_prompts(a, engine.text_pipeline)
    report = {"arguments": vars(a), "local": engine.metadata(), "peer": remote,
              "baseline": "local_replay serial reference", "audit_excluded": True,
              "audit_mode": a.audit_mode,
              "decode_backend": getattr(a, "decode_backend", "dynamic"),
              "decoder_preparations": engine.decoder_preparations,
              "decoder_capture_scope": "once per (length,decode), before untimed warmup; no capture in measured requests or trainer",
              "reuse_retention_clock": "host monotonic since prefill forward returns (CPU completion; CUDA submission boundary, not synchronized device completion); excludes host prefill call duration",
              "reuse_ttl_policy": "checked at update release, not a background eviction deadline; expired graphs discarded then prompt recomputed at the same validated version; stale versions abort",
              "retained_lifetime_semantics": "host lifetime until prompt hidden reference discarded: at expiry or after train returns; not exact GPU allocation lifetime",
              "delay_semantics": "update-release/scheduling delay after response; prompt targets already known; not delayed supervision",
              "legacy_field_semantics": {"feedback_wait_seconds": "alias of release_wait_seconds",
                                         "submit_after_ready_seconds": "alias of submit_after_release_seconds",
                                         "delay": "configured release_delay_seconds"},
              "wall_seconds_semantics": "continuous arm after reset through final durable publication; includes inter-request bookkeeping and, in full mode, preceding audits/report writes",
              "correctness_policy": "finite exact equality, atol=rtol=0 for every tensor" if a.audit_mode == "full"
                  else "numerical correctness NOT newly checked; run a separate full preflight",
              "numeric_correctness_checked": a.audit_mode == "full",
              "publication_validation_passed": None,
              "fixed_output_tokens_passed": True if a.continuation == "fixed" else None,
              "conditions": [], "passed": True if a.audit_mode == "full" else None, "complete": False}
    json_save(root / "report.json", report)
    groups = text_prompts if a.raw_text else ((length, pilot.inputs(engine.model, length, a, engine.device))
                                             for length in a.lengths)
    for length, prompts in groups:
        # Same pointer-stable model serves all arms; capture only once per shape.
        for prompt in prompts if a.raw_text else prompts[:1]:
            engine.prepare_decoder(engine.text_pipeline.encode(prompt) if a.raw_text else prompt, a.decode)
        json_save(root / "report.json", report)
        # Warm all measured paths and shapes, including durable/network work, then reset.
        for arm in a.arms:
            engine.reset()
            run = "warm-" + uuid.uuid4().hex
            directory = root / run
            mkdir(directory)
            if arm == "separate":
                peer.call("/reset", {"run": run, "identity": engine.identity()})
            for step in range(a.warmups):
                request(engine, peer, run, directory, prompts[step % len(prompts)],
                        step+1, arm, 0., a.decode, None)
        for delay in a.delays:
            for repeat in range(a.repeats):
                references, outputs = [], []
                # Reference first; rotate candidate order to reduce candidate-order drift.
                candidates = [arm for arm in a.arms if arm != "local_replay"]
                order = ["local_replay"] + (candidates if repeat % 2 == 0 else candidates[::-1])
                if a.raw_text and a.audit_mode == "timing":
                    ordered = list(a.arms)
                    shift = repeat % len(ordered)
                    order = ordered[shift:] + ordered[:shift]
                condition = {"length": length, "delay": delay, "repeat": repeat,
                             "release_delay_seconds": delay,
                             "order": order, "arms": {}}
                report["conditions"].append(condition)
                for arm in order:
                    engine.reset()
                    run = f"l{length}-d{delay}-r{repeat}-{arm}-".replace(".", "_") + uuid.uuid4().hex[:12]
                    directory = root / run
                    mkdir(directory)
                    if arm == "separate":
                        reset, _ = peer.call("/reset", {"run": run, "identity": engine.identity()})
                        if reset != {"version": 0, "digest": digest(engine.initial)}:
                            raise ValueError("reset mismatch")
                        json_save(directory / "manifest.json", {"run": run, "version": 0,
                                  "log_index": 0, "adapter_sha256": reset["digest"],
                                  "trainer_checkpoint": "checkpoint-0000.pt"})
                    else:
                        engine.checkpoint(directory)
                    records = []
                    condition["arms"][arm] = {"run": run, "steps": records}
                    synchronize()
                    arm_start = time.perf_counter()
                    for step in range(a.steps):
                        forced = outputs[step] if arm != "local_replay" and a.continuation == "fixed" else None
                        record, output, logits, publication_end = request(engine, peer, run, directory,
                            prompts[step % len(prompts)], step+1, arm, delay, a.decode, forced)
                        if arm == "local_replay":
                            outputs.append(output)
                        if a.continuation == "fixed":
                            record["fixed_output_tokens_passed"] = torch.equal(outputs[step], output)
                            report["fixed_output_tokens_passed"] &= record["fixed_output_tokens_passed"]
                        if a.audit_mode == "timing":
                            assert logits is None
                            record["numeric_correctness_checked"] = False
                            record["audit_seconds_excluded"] = 0.
                            records.append(record)
                            continue
                        audit_start = time.perf_counter()
                        if arm == "separate":
                            reply, _ = peer.call("/state", {"run": run, "version": step+1})
                            state = reply["state"]
                            # Compare applied serving adapters as well as trainer adapters/moments.
                            applied = {"adapter/"+n: t for n, t in engine.adapter().items()}
                            application = compare({n: state[n] for n in applied}, applied)
                            record["publication_audit"] = application
                            report["passed"] &= application["passed"]
                        else:
                            state = engine.audit()
                        state["served_logits"] = logits.cpu().clone()
                        state["output_tokens"] = output.clone()
                        del logits
                        if arm == "local_replay":
                            references.append(state)
                            check = compare(state, state)  # Also reject non-finite reference.
                        else:
                            check = compare(references[step], state)
                        record["correctness"] = check
                        record["audit_seconds_excluded"] = time.perf_counter() - audit_start
                        report["passed"] &= check["passed"]
                        records.append(record)
                        json_save(directory / "steps.json", records)
                        json_save(root / "report.json", report)
                    condition["arms"][arm]["total_seconds"] = sum(r["total_seconds"] for r in records)
                    condition["arms"][arm]["wall_seconds"] = publication_end - arm_start
                    condition["arms"][arm]["wall_includes_numeric_audit"] = a.audit_mode == "full"
                    json_save(directory / "steps.json", records)
                    json_save(root / "report.json", report)
                    print(json.dumps({"run": run, "total_seconds": condition["arms"][arm]["total_seconds"],
                                      "passed_so_far": report["passed"]}), flush=True)
                baseline = condition["arms"]["local_replay"]["total_seconds"]
                condition["replay_over_arm"] = {arm: baseline / v["total_seconds"]
                                                for arm, v in condition["arms"].items()}
                wall_baseline = condition["arms"]["local_replay"]["wall_seconds"]
                condition["replay_over_arm_wall"] = {arm: wall_baseline / v["wall_seconds"]
                                                     for arm, v in condition["arms"].items()}
                json_save(root / "report.json", report)
    if peer:
        peer.conn.close()
    report["complete"] = True
    report["publication_validation_passed"] = True
    report["driver_seconds_including_setup_warmup_audit"] = time.perf_counter() - driver_start
    report["total_measured_seconds"] = sum(v["total_seconds"] for c in report["conditions"]
                                             for v in c["arms"].values())
    report["total_audit_seconds_excluded"] = sum(r["audit_seconds_excluded"]
        for c in report["conditions"] for v in c["arms"].values() for r in v["steps"])
    report["total_arm_wall_seconds"] = sum(v["wall_seconds"] for c in report["conditions"]
                                          for v in c["arms"].values())
    json_save(root / "report.json", report)
    if report["passed"] is False or report["fixed_output_tokens_passed"] is False:
        raise SystemExit("Correctness FAILED; inspect report.json tensor maxdiffs")
    print(json.dumps({"output": str(root), "passed": report["passed"],
                      "numeric_correctness_checked": report["numeric_correctness_checked"],
                      "publication_validation_passed": True,
                      "fixed_output_tokens_passed": report["fixed_output_tokens_passed"]}), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["server", "client"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--raw-text", action="store_true", help="Train through a raw UTF-8 interaction log on the separate peer")
    p.add_argument("--distill", action="store_true", help="Enable trusted private distillation corpus endpoint")
    p.add_argument("--raw-response", action="store_true")
    p.add_argument("--text-prompts", help="JSON array of raw prompts for --raw-text client")
    p.add_argument("--resource-profile", action="store_true", help="Collect per-request GPU kernel profiles in a separate timing run")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", help="Trainer durable root (server)")
    p.add_argument("--output", help="New client results directory")
    p.add_argument("--peer", help="http://PRIVATE_IP:8765")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024])
    p.add_argument("--delays", "--release-delays", dest="delays", type=float, nargs="+",
                   default=[0., .25, 1.], help="Update-release scheduling delays after response, not supervision latency")
    p.add_argument("--audit-mode", choices=["full", "timing"], default="full")
    p.add_argument("--warmups", type=int, default=3, help="Untimed updates per arm and length before measured resets")
    p.add_argument("--reuse-ttl-seconds", type=float, default=None,
                   help="Nonnegative retained-prefill TTL checked at update release; omitted disables eviction")
    p.add_argument("--decode", type=int, default=16)
    p.add_argument("--decode-backend", choices=["dynamic", "graph"], default="dynamic",
                   help="Dynamic KV decode (default) or pre-captured FastDecoder CUDA graph; no fallback")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--continuation", choices=["fixed", "greedy"], default="fixed")
    p.add_argument("--timeout", type=float, default=120.)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    a = p.parse_args()
    if a.reuse_ttl_seconds is not None and (not math.isfinite(a.reuse_ttl_seconds) or a.reuse_ttl_seconds < 0):
        p.error("--reuse-ttl-seconds must be finite and nonnegative")
    a.model, a.revision, a.rank, a.seed, a.lr = "Qwen/Qwen2.5-1.5B", REVISION, 8, 1729, 1e-4
    if a.smoke:
        a.lengths, a.decode, a.threads = [16, 32], 4, 1
    if (min(a.lengths) < 2 or max(a.lengths) + a.decode > 4096 or
            min(a.steps, a.repeats, a.decode, a.threads, a.warmups) < 1 or
            any(not 0 <= d <= 60 for d in a.delays) or not 0 < a.timeout <= 600):
        p.error("Invalid workload sizes, delay (0..60) or timeout (0..600]")
    if len(a.arms) != len(set(a.arms)) or "local_replay" not in a.arms:
        p.error("Unique arms including local_replay required")
    if a.mode == "server" and not a.root:
        p.error("server requires --root")
    if a.mode == "client" and (not a.output or ("separate" in a.arms and not a.peer)):
        p.error("client requires --output and --peer when separate is enabled")
    if a.raw_text and (a.reuse_ttl_seconds is not None or any(a.delays) or a.continuation != "greedy"):
        p.error("raw text requires --delays 0 --continuation greedy and no reuse TTL")
    if a.raw_text and a.mode == "client" and not (a.text_prompts or a.smoke):
        p.error("raw text client requires --text-prompts")
    if a.resource_profile and (not a.raw_text or a.smoke or a.audit_mode != "timing"):
        p.error("resource profiling requires raw text, CUDA, and --audit-mode timing")
    return a


if __name__ == "__main__":
    args = arguments()
    server(args) if args.mode == "server" else client(args)
