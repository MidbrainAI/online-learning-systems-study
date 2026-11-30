"""Local correctness gate: real token sequences, tiny FP32 Qwen, no cloud launch."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

from distill_cost import F, answer_logits, d, decode_recorded, split, update
from text_pipeline import TextPipeline


def paired_step(e, x, y, replay):
    if replay:
        with torch.no_grad():
            served = decode_recorded(e, x, y)
    logits = decode_recorded(e, x, y)
    if replay:
        torch.testing.assert_close(served, logits.detach(), rtol=0, atol=0)
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    before = d.digest(e.adapter())
    update(e, loss)
    grads = {k: p.grad for k, p in d.pilot.parameters(e.model).items()}
    assert all(g is not None and g.isfinite().all() for g in grads.values())
    assert any(torch.count_nonzero(g) for g in grads.values())
    after = d.digest(e.adapter())
    assert after != before
    return dict(logits=d.digest({"logits": logits}), loss=float(loss.detach()),
                gradients=d.digest(grads), adapter=after, optimizer_and_state=d.digest(e.audit()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--tokenizer", required=True, help="Local pinned Qwen tokenizer directory")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cfg = SimpleNamespace(smoke=True, seed=1729, lr=1e-4, rank=8, threads=1,
                          attn_implementation="sdpa", decode_backend="dynamic")
    e = d.Engine(cfg)
    tok = TextPipeline(cfg, e.device)
    tok.tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    e.base.resize_token_embeddings(len(tok.tokenizer))
    # Resizing replaces the embedding/head. Only LoRA may be trainable.
    for n, param in e.base.named_parameters():
        param.requires_grad_("lora_" in n)
    report = {}
    for shape, rows in json.loads(a.records.read_text()).items():
        checks = []
        for replay in (False, True):
            e.reset()
            for i, row in enumerate(rows):
                full, task = split(row["input"])
                assert task == row["input"] and full == "Use the passage to answer the question.\n\n" + task
                x, z, y = map(tok.encode, (full, task, row["output"]))
                assert y.numel() == int(shape) and tok.decode(y) == row["output"]
                if not replay:
                    layouts = {}
                    for role, prefix in (("teacher", x), ("student", z), ("online", x)):
                        with torch.no_grad():
                            # Independent sequential reference for every answer logit.
                            if role != "online":
                                torch.testing.assert_close(answer_logits(e, prefix, y),
                                                           decode_recorded(e, prefix, y),
                                                           atol=2e-5, rtol=2e-5)
                        n = prefix.numel()
                        layouts[role] = dict(prefix_ids=prefix.flatten().tolist(),
                                             prediction_positions=list(range(n-1, n-1+y.numel())),
                                             loss_mask=[0]*(n-1)+[1]*y.numel())
                    checks.append(dict(task=task, instructed_task=full, response=row["output"],
                                       targets=y.flatten().tolist(), layouts=layouts))
                step = paired_step(e, x, y, replay)
                if replay:
                    if step != checks[i]["retained"]:
                        raise RuntimeError(f"nonidentical update: shape={shape} row={i}")
                    checks[i]["recomputed"] = step
                else:
                    checks[i]["retained"] = step
        report[shape] = checks
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print({k: len(v) for k, v in report.items()}, "matched updates")


if __name__ == "__main__":
    main()
