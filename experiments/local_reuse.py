"""Single-GPU retain vs identical sequential recomputation, forced recorded responses."""
import argparse
import json
import time
from pathlib import Path

import torch
from distill_cost import decode_recorded, split, update, d, F
from text_pipeline import TextPipeline
from validate_distill import paired_step


def timed_stream(e, rows, replay):
    e.reset()
    samples = []
    for x, y in rows:
        d.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.set_grad_enabled(not replay):
            logits = decode_recorded(e, x, y)
        d.synchronize()
        t1 = time.perf_counter()
        serve_peak = torch.cuda.max_memory_allocated()
        if replay:
            del logits
            logits = decode_recorded(e, x, y)
            d.synchronize()
        t2 = time.perf_counter()
        update(e, F.cross_entropy(logits.flatten(0, 1), y.flatten()))
        d.synchronize()
        t3 = time.perf_counter()
        samples.append(dict(serve=t1-t0, replay=t2-t1, backward_step=t3-t2,
                            total=t3-t0, serve_peak=serve_peak, peak=torch.cuda.max_memory_allocated()))
        del logits
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "records", "output"):
        p.add_argument("--" + flag, required=True)
    a = p.parse_args()
    a.smoke, a.threads, a.seed, a.lr, a.rank = False, 2, 1729, 1e-4, 8
    a.attn_implementation, a.decode_backend, a.revision = "sdpa", "dynamic", d.REVISION
    e = d.Engine(a)
    tok = TextPipeline(a, e.device)
    report = dict(runtime=e.metadata(), shapes={})
    output = Path(a.output)
    for shape, records in json.loads(Path(a.records).read_text()).items():
        rows = [(tok.encode(split(r["input"])[0]), tok.encode(r["output"])) for r in records]
        assert all(y.numel() == int(shape) and tok.decode(y) == r["output"]
                   for (_, y), r in zip(rows, records))
        audits = []
        for replay in (False, True):
            e.reset()
            audits.append([paired_step(e, x, y, replay) for x, y in rows])
        if audits[0] != audits[1]:
            raise RuntimeError(f"{shape}: retain/recompute correctness mismatch")
        blocks = []
        for rep in range(4):
            block = {}
            for replay in ((False, True) if rep % 2 == 0 else (True, False)):
                block["recompute" if replay else "retain"] = timed_stream(e, rows, replay)
            blocks.append(block)
        report["shapes"][shape] = dict(audits=audits, blocks=blocks)
        output.write_text(json.dumps(report, indent=2))
        print(shape, "validated and measured", flush=True)


if __name__ == "__main__":
    main()
