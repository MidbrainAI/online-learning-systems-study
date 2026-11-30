"""Cost of logged context distillation vs retained-decode response-loss proxy.

Same recorded interaction text, six ordered batch-one AdamW steps. Offline
serves the stream, trains a student, then returns one adapter. Online takes
one resident update per interaction. The objectives deliberately differ.
"""
import argparse
import json
import time
import uuid
from pathlib import Path

import deployment as d
import torch
import torch.nn.functional as F
from text_pipeline import TextPipeline, phase, profile, tensor_hash


def split(text):
    context, sep, question = text.rpartition("\n\nQuestion: ")
    if not sep or not context or not question:
        raise ValueError("expected a passage and question")
    return "Use the passage to answer the question.\n\n" + text, text


def update(e, loss):
    e.optimizer.zero_grad(set_to_none=True)
    loss.backward()
    e.optimizer.step()
    e.loss = loss.detach()
    e.version += 1


def answer_logits(e, prefix, y):
    # Last prefix position predicts y[0]. Only answer positions need LM heads.
    h = e.base.model(input_ids=torch.cat((prefix, y[:, :-1]), 1),
                     use_cache=False).last_hidden_state[:, -y.shape[1]:]
    return e.base.lm_head(h).float()


def decode_recorded(e, prefix, y):
    out = e.backbone(prefix)
    logits = [e.base.lm_head(out.last_hidden_state[:, -1:]).float()]
    for i in range(y.shape[1]-1):
        out = e.base.model(input_ids=y[:, i:i+1], past_key_values=out.past_key_values,
                           use_cache=True, return_dict=True)
        logits.append(e.base.lm_head(out.last_hidden_state).float())
    return torch.cat(logits, 1)


def peak(e):
    return torch.cuda.max_memory_allocated() if e.device.type == "cuda" else None


def retention_control(e, tok, rows):
    """Paired serving-only measurements on the very same unchanged module instance."""
    e.reset()
    gpu = e.device.type == "cuda"
    result = []
    for i, (row, y) in enumerate(rows):
        x = tok.encode(split(row["input"])[0])
        reference = None
        pair = {}
        # Warm each mode for this shape outside its timer.
        for warm in (True, False):
            for retain in ((False, True) if i % 2 == 0 else (True, False)):
                d.synchronize()
                if gpu:
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                start = time.perf_counter()
                with torch.set_grad_enabled(retain):
                    logits = decode_recorded(e, x, y)
                d.synchronize()
                elapsed = time.perf_counter() - start
                if not warm:
                    pair["retained" if retain else "no_grad"] = {
                        "seconds": elapsed, "peak_extra_bytes": peak(e)-base if gpu else None,
                        "live_extra_bytes": torch.cuda.memory_allocated()-base if gpu else None}
                    values = logits.detach().cpu().clone()
                    if logits.requires_grad != retain or not torch.isfinite(values).all():
                        raise RuntimeError("invalid serving control")
                    if reference is not None and not torch.equal(values, reference):
                        raise RuntimeError(f"serving logits differ for interaction {i}")
                    reference = values
                del logits
        result.append(pair)
    return result


def offline_train(e, tok, root, obj):
    rows = obj["rows"]
    if not 1 <= len(rows) <= 6:
        raise ValueError("invalid corpus size")
    initial = d.digest(e.initial)
    phases, losses, hashes = {}, [], []
    if e.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with profile(obj["profile"], root / "trainer-1.json") as gpu:
        cpu, wall = time.process_time(), time.perf_counter()
        for i, row in enumerate(rows):
            with phase(phases, f"tokenize_{i}"):
                full, short = split(row["input"])
                x, z, y = (tok.encode(v) for v in (full, short, row["output"]))
            # Serving used the reset adapter (zero initial LoRA contribution).
            # Disable LoRA to hold the offline teacher fixed as the student learns.
            with phase(phases, f"teacher_{i}"), torch.no_grad(), e.model.disable_adapter():
                target = answer_logits(e, x, y).softmax(-1)
                d.synchronize()
            with phase(phases, f"student_{i}"):
                logits = answer_logits(e, z, y)
                loss = F.kl_div(logits.log_softmax(-1), target, reduction="sum") / y.numel()
                update(e, loss)
                d.synchronize()
            losses.append(float(loss.detach()))
            hashes.append(tensor_hash(y))
        with phase(phases, "checkpoint_and_export"):
            checkpoint = e.checkpoint(root)
            adapter = e.adapter()
            sha = d.digest(adapter)
        cpu, wall = time.process_time()-cpu, time.perf_counter()-wall
    if not all(0 <= loss < float("inf") for loss in losses) or sha == initial:
        raise RuntimeError("invalid offline update")
    return dict(adapter=adapter, digest=sha, checkpoint_bytes=checkpoint, version=e.version,
                CPU=cpu, wall=wall, phases=phases, profile=gpu, loss=losses, hashes=hashes,
                peak_bytes=peak(e))


def block(e, tok, peer, rows, root, arm, instrument):
    d.mkdir(root)
    e.reset()
    ref = d.digest(e.initial)
    separate = arm == "offline"
    if separate:
        # Online retained-decode blocks can exceed the trainer's idle HTTP
        # timeout. Start each independent offline block on a fresh connection.
        peer.conn.close()
        peer.call("/reset", {"run": root.name, "identity": e.identity()})
    phases, losses, hashes = {}, [], []
    reply, wire = {}, {}
    table = root / "interactions.jsonl"
    if e.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with profile(instrument, root / "serving-1.json") as gpu:
        cpu, wall = time.process_time(), time.perf_counter()
        for i,(row,forced) in enumerate(rows):
            with phase(phases, f"serve_{i}"):
                x = tok.encode(split(row["input"])[0])
                with torch.set_grad_enabled(not separate):
                    logits = decode_recorded(e, x, forced)
                output = forced.cpu()
                if separate:
                    del logits
                # The tiny CPU model uses a synthetic byte mapping with no decoder.
                response = row["output"] if e.a.smoke else tok.decode(output)
                if response != row["output"]:
                    raise RuntimeError("response text mismatch")
            if separate:
                with phase(phases, f"log_{i}"):
                    import os
                    with table.open("ab") as f:
                        f.write((json.dumps(dict(input=row["input"], output=response),
                                            ensure_ascii=False) + "\n").encode())
                        f.flush()
                        os.fsync(f.fileno())
                    d.fsync_dir(root)
            else:
                with phase(phases, f"resident_backward_{i}"):
                    loss = F.cross_entropy(logits.flatten(0,1), forced.flatten())
                    update(e, loss)
                    d.synchronize()
                    losses.append(float(loss.detach()))
                    del logits, loss
            hashes.append(tensor_hash(output))
        if separate:
            with phase(phases, "read_log"):
                corpus = [json.loads(line) for line in table.read_text().splitlines()]
            with phase(phases, "transfer_train_return"):
                reply, wire = peer.call("/distill", {"run":root.name, "rows":corpus, "profile":instrument})
            with phase(phases, "install"):
                adapter = reply.pop("adapter")
                if (d.digest(adapter) != reply["digest"] or reply["hashes"] != hashes
                        or reply["version"] != len(rows)):
                    raise RuntimeError("offline return mismatch")
                e.apply(adapter)
                e.version = reply["version"]
                d.synchronize()
        cpu, wall = time.process_time()-cpu, time.perf_counter()-wall
    sha = d.digest(e.adapter())
    if (sha == ref or e.version != len(rows) or separate and sha != reply["digest"]
            or not all(0 < v < float("inf") for v in losses)):
        raise RuntimeError("update or installation check failed")
    return dict(arm=arm, wall=wall, CPU=cpu, phases=phases, profile=gpu, trainer=reply,
                peak_bytes=peak(e), log_bytes_each_direction=table.stat().st_size if separate else 0,
                hashes=hashes, loss=losses, adapter_sha256=sha, transfer=wire,
                response_lengths=[y.numel() for _,y in rows])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--peer", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--smoke", action="store_true")
    a=p.parse_args()
    a.model,a.revision,a.seed,a.lr,a.rank="Qwen/Qwen2.5-1.5B",d.REVISION,1729,1e-4,8
    a.attn_implementation,a.threads,a.audit_mode="sdpa",1 if a.smoke else 2,"timing"
    a.decode_backend="dynamic"
    root=Path(a.output); d.mkdir(root)
    e=d.Engine(a); tok=TextPipeline(a,e.device); peer=d.Peer(a.peer,600)
    if e.identity()!=peer.call("/health")[0]["identity"]:
        raise RuntimeError("peer runtime mismatch")
    records=json.loads(Path(a.records).read_text())
    result={"serving_protocol":"shared eager prefill + dynamic KV decode, forced recorded tokens",
            "objective":"online retained eager response CE proxy; offline fixed-context teacher KL",
            "runtime":e.metadata(),"retention_control":{},"blocks":[]}
    for shape,items in records.items():
        rows=[(row,tok.encode(row["output"])) for row in items]
        result["retention_control"][shape] = retention_control(e, tok, rows)
        for mode,repeats in (("warm",1),("timing",1 if a.smoke else 3),("profile",0 if a.smoke else 1)):
            selected=rows if mode=="timing" else rows[:1]
            for rep in range(repeats):
                pair={}
                for arm in (("online","offline") if rep%2 else ("offline","online")):
                    pair[arm]=block(e,tok,peer,selected,root/(arm+"-"+uuid.uuid4().hex),
                                    arm,mode=="profile")
                if pair["offline"]["hashes"]!=pair["online"]["hashes"]:
                    raise RuntimeError("different interactions")
                if mode!="warm":
                    result["blocks"].append(dict(shape=shape,mode=mode,repeat=rep,arms=pair))
                    d.json_save(root/"report.json",result)
    peer.conn.close()
    result["complete"]=True
    d.json_save(root/"report.json",result)


if __name__=="__main__":
    main()
