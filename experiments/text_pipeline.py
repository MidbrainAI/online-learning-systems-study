"""Raw-text lifecycle variant. The trainer keeps the only training-input log."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

import deployment as dep


@contextmanager
def profile(enabled, path):
    if not enabled:
        yield {}
        return
    result = {}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as p:
        yield result
        dep.synchronize()
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    totals = {}
    for event in events:
        category = event.get("cat", "").lower()
        if event.get("ph") == "X" and category in {"kernel", "gpu_memcpy", "gpu_memset"}:
            totals[category] = totals.get(category, 0.) + event["dur"]
    if not totals.get("kernel"):
        raise RuntimeError("CUDA profile contains no kernel durations")
    result.update(device_event_microseconds=totals, trace_file=path.name)


@contextmanager
def phase(report, name):
    wall, cpu = time.perf_counter(), time.process_time()
    with torch.profiler.record_function(name):
        yield
    report[name] = {"wall_seconds": time.perf_counter()-wall,
                    "process_cpu_seconds": time.process_time()-cpu}


class TextPipeline:
    def __init__(self, args, device):
        self.device = device
        self.tokenizer = None if args.smoke else AutoTokenizer.from_pretrained(
            args.model, revision=args.revision, use_fast=True)

    def encode(self, prompt):
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be nonempty text")
        ids = (self.tokenizer.encode(prompt, add_special_tokens=False) if self.tokenizer else
               [3 + n % 125 for n in prompt.encode("utf-8")])
        if not 2 <= len(ids) <= 4096:
            raise ValueError("expected 2..4096 prompt tokens")
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def decode(self, output):
        ids = output[0].tolist()
        if self.tokenizer:
            return self.tokenizer.decode(ids, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)
        return "".join(chr(32 + n % 95) for n in ids)

    def train_received(self, engine, directory, obj):
        phases = {}
        with phase(phases, "persist_and_read_text"):
            record, num_bytes = persist_and_read(directory, obj["index"], obj["text"])
        with profile(obj.get("profile", False),
                     directory / f"trainer-{obj['index']}.json") as gpu:
            with phase(phases, "training_retokenize"):
                ids = self.encode(record["input"])
                if tensor_hash(ids) != obj["prompt_sha256"]:
                    raise ValueError("trainer tokenization differs from serving")
            with phase(phases, "train_replay"):
                engine.train(ids)
                dep.synchronize()
            with phase(phases, "trainer_checkpoint_and_adapter"):
                checkpoint_bytes = engine.checkpoint(directory)
                adapter = engine.adapter()
                digest = dep.digest(adapter)
        return {"version": engine.version, "adapter": adapter, "digest": digest,
                "checkpoint": f"checkpoint-{engine.version:04d}.pt",
                "trainer_phases": phases, "trainer_profile": gpu,
                "training_text_log_read_bytes": num_bytes,
                "training_text_log_write_bytes": num_bytes,
                "trainer_checkpoint_bytes": checkpoint_bytes}


def persist_and_read(directory, index, record):
    if set(record) != {"input", "output"} or not all(isinstance(x, str) for x in record.values()):
        raise ValueError("training record must contain input and output text")
    payload = (json.dumps({"index": index, **record}, ensure_ascii=False,
                          separators=(",", ":")) + "\n").encode("utf-8")
    # Close and reopen the durable record; the read may hit the page cache.
    path = directory / "interactions.jsonl"
    with path.open("ab") as f:
        offset = f.tell()
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    dep.fsync_dir(directory)
    with path.open("rb") as f:
        f.seek(offset)
        data = f.readline()
    if data != payload:
        raise IOError("persisted record mismatch")
    return json.loads(data), len(data)


def tensor_hash(ids):
    return dep.digest({"ids": ids})


def load_prompts(args, pipeline):
    path = Path(args.text_prompts) if args.text_prompts else None
    raw = path.read_bytes() if path else json.dumps([
        "What is a retained activation?", "Why replay the prompt?", "How is an adapter published?"
    ]).encode()
    texts = json.loads(raw)
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError("expected a nonempty JSON array of strings")
    lengths = [pipeline.encode(text).shape[1] for text in texts]
    if max(lengths) + args.decode > 4096:
        raise ValueError("prompt and response exceed decoder capacity")
    args.text_source_sha256 = hashlib.sha256(raw).hexdigest()
    args.text_prompt_token_lengths = lengths
    # Prepare each observed length outside timing, but preserve interaction order.
    return [(max(lengths), texts)]


def request_text(engine, peer, run, directory, prompt, index, arm, decode, forced):
    if engine.version != index-1 or forced is not None:
        raise ValueError("expected greedy serving from the preceding version")
    pipeline, phases = engine.text_pipeline, {}
    measured_profile = engine.a.resource_profile and not run.startswith("warm-")
    dep.synchronize()
    engine.decode_live_bytes = None
    use_cuda = engine.device.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(engine.device)
    with profile(measured_profile, directory / f"serving-{index}.json") as gpu:
        start, cpu = time.perf_counter(), time.process_time()
        with phase(phases, "serve_tokenize"):
            ids = pipeline.encode(prompt)
        with phase(phases, "serve_prefill_and_generate"):
            hidden, output, logits, _ = engine.serve(ids, decode, arm == "local_reuse")
            response = pipeline.decode(output)
        response_at = time.perf_counter()
        result, transfer = {}, {}
        if arm == "separate":
            with phase(phases, "remote_pipeline_rpc"):
                result, transfer = peer.call("/train", {"run": run, "index": index,
                    "text": {"input": prompt, "output": response},
                    "prompt_sha256": tensor_hash(ids), "profile": measured_profile})
            with phase(phases, "install_and_commit"):
                if result["version"] != index or dep.digest(result["adapter"]) != result["digest"]:
                    raise ValueError("invalid publication version/digest")
                engine.apply(result["adapter"])
                engine.version = index
                dep.synchronize()
                manifest = directory / "manifest.json"
                dep.json_save(manifest, {"run": run, "version": index, "log_index": index,
                    "adapter_sha256": result["digest"], "trainer_checkpoint": result["checkpoint"]})
                checkpoint_bytes = manifest.stat().st_size
        else:
            with phase(phases, "local_train"):
                engine.train(ids, hidden)
                del hidden
                dep.synchronize()
            with phase(phases, "local_checkpoint"):
                checkpoint_bytes = engine.checkpoint(directory)
        dep.synchronize()
        end, cpu_seconds = time.perf_counter(), time.process_time()-cpu
        peak = torch.cuda.max_memory_allocated(engine.device) if use_cuda else None
        reserved = torch.cuda.max_memory_reserved(engine.device) if use_cuda else None
    metrics = {k: v for k, v in result.items() if k not in
               {"version", "adapter", "digest", "checkpoint"}}
    return {"index": index, "served_version": index-1, "published_version": engine.version,
            "total_seconds": end-start, "response_seconds": response_at-start,
            "update_publish_seconds": end-response_at, "process_cpu_seconds": cpu_seconds,
            "serving_phases": phases, "serving_profile": gpu,
            "serving_peak_allocated_bytes": peak, "serving_peak_reserved_bytes": reserved,
            "serving_live_bytes_at_decode_entry": engine.decode_live_bytes,
            "serving_durable_write_bytes": checkpoint_bytes,
            "prompt_tokens": ids.shape[1], "output_sha256": tensor_hash(output),
            **metrics, **transfer}, output, logits, end
