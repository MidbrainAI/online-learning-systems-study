"""Matched response update: raw request to resident adapter ready for the next request."""
import argparse
import json
from pathlib import Path
import time
import uuid

import torch
import torch.nn.functional as F

import deployment as d
from distill_cost import decode_recorded, peak, split, update
from text_pipeline import TextPipeline, persist_and_read, phase, tensor_hash


def reset_peak(e):
    if e.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def audit(e, x, y, logits):
    gradients = {k: p.grad for k, p in d.pilot.parameters(e.model).items()}
    if not all(g is not None and g.isfinite().all() for g in gradients.values()):
        raise RuntimeError("missing or nonfinite gradient")
    return dict(input=tensor_hash(x), response=tensor_hash(y), logits=tensor_hash(logits),
                gradients=d.digest(gradients), state=d.digest(e.audit()))


def train_record(e, tok, root, obj):
    phases = {}
    reset_peak(e)
    cpu = time.process_time()
    with phase(phases, "persist_read"):
        record, size = persist_and_read(root, obj["index"], obj["text"])
    with phase(phases, "retokenize"):
        x, y = tok.encode(record["input"]), tok.encode(record["output"])
        d.synchronize()
    with phase(phases, "replay"):
        logits = decode_recorded(e, x, y)
        d.synchronize()
    with phase(phases, "backward_step"):
        update(e, F.cross_entropy(logits.flatten(0, 1), y.flatten()))
        d.synchronize()
    with phase(phases, "checkpoint_export"):
        checkpoint = e.checkpoint(root)
        adapter = e.adapter()
    return dict(version=e.version, adapter=adapter, checkpoint_bytes=checkpoint,
                log_read_bytes=size, log_write_bytes=size, phases=phases,
                cpu=time.process_time()-cpu, peak_bytes=peak(e),
                audit=audit(e, x, y, logits) if obj["audit"] else None)


def request(e, tok, peer, run, prompt, y, expected_text, offline, check):
    phases = {}
    reset_peak(e)
    d.synchronize()
    start, cpu = time.perf_counter(), time.process_time()
    with phase(phases, "serve"):
        x = tok.encode(prompt)
        with torch.set_grad_enabled(not offline):
            logits = decode_recorded(e, x, y)
        response = expected_text if e.a.smoke else tok.decode(y)
        if response != expected_text:
            raise ValueError("response did not round-trip")
        d.synchronize()
    serve_peak = peak(e)
    trainer, wire = {}, {}
    if offline:
        serving_hash = tensor_hash(logits) if check else None
        del logits
        with phase(phases, "trainer_rpc"):
            trainer, wire = peer.call("/response", dict(run=run, index=e.version+1,
                text=dict(input=prompt, output=response), audit=check))
        with phase(phases, "install"):
            if trainer["version"] != e.version + 1:
                raise ValueError("wrong adapter version")
            e.apply(trainer.pop("adapter"))
            e.version = trainer["version"]
            d.synchronize()
    else:
        with phase(phases, "backward_step"):
            update(e, F.cross_entropy(logits.flatten(0, 1), y.flatten()))
            d.synchronize()
    result = dict(seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                  phases=phases, trainer=trainer, transfer=wire,
                  serving_peak_bytes=serve_peak, server_peak_bytes=peak(e))
    if check:
        signature = trainer["audit"] if offline else audit(e, x, y, logits)
        if offline and (signature["logits"] != serving_hash or signature["input"] != tensor_hash(x)
                        or signature["response"] != tensor_hash(y)):
            raise ValueError("serving and raw-text replay differ")
        result["audit"] = dict(**signature, installed=d.digest(e.adapter()))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("peer", "records", "output"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.model, a.revision, a.rank, a.seed, a.lr = "Qwen/Qwen2.5-1.5B", d.REVISION, 8, 1729, 1e-4
    a.attn_implementation, a.decode_backend, a.threads = "sdpa", "dynamic", 1 if a.smoke else 2
    e = d.Engine(a)
    tok, peer = TextPipeline(a, e.device), d.Peer(a.peer, 600)
    if peer.call("/health")[0]["identity"] != e.identity():
        raise RuntimeError("peer identity differs")
    report = dict(runtime=e.metadata(), protocol="forced recorded responses; checkpoint and return "
                  "per offline update; online adapter stays resident; one HTTP RPC per offline record. "
                  "Trainer phases nested in trainer_rpc; shared testbed has two provisioned hosts.",
                  blocks=[])
    for shape, records in json.loads(Path(a.records).read_text()).items():
        # Only the forced response schedule is prepared before timing. Request
        # prompts are tokenized in serving; the trainer receives raw text only.
        rows = [(split(r["input"])[0], tok.encode(r["output"]), r["output"]) for r in records]
        if not all(y.numel() == int(shape) for _, y, _ in rows):
            raise ValueError("unexpected response length")
        for rep in range(-1, 1 if a.smoke else 4):
            pair = {}
            for offline in ((True, False) if rep % 2 == 0 else (False, True)):
                run = uuid.uuid4().hex
                e.reset()
                if offline:
                    peer.conn.close()
                    peer.call("/reset", dict(run=run, identity=e.identity()))
                arm = "offline" if offline else "online"
                pair[arm] = [request(e, tok, peer, run, x, y, text, offline, rep == -1)
                             for x, y, text in rows]
            if rep == -1:
                if [r["audit"] for r in pair["offline"]] != [r["audit"] for r in pair["online"]]:
                    raise RuntimeError(f"nonidentical raw-text updates: {shape}")
            report["blocks"].append(dict(shape=shape, mode="audit" if rep == -1 else "timing",
                                         repeat=rep, arms=pair))
            d.json_save(Path(a.output), report)
            print(shape, rep, "complete", flush=True)
    peer.conn.close()
    report["complete"] = True
    d.json_save(Path(a.output), report)


if __name__ == "__main__":
    main()
