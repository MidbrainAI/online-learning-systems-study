#!/usr/bin/env python3
"""Paired, ordered LoRA prompt-loss updates: replay vs retained forward."""
import argparse
import json
import os
import platform
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

# Must precede CUDA initialization; no stochastic dropout or TF32 in either arm.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn.functional as F
import transformers
import peft
from transformers import AutoConfig, AutoModelForCausalLM, Qwen2Config
from peft import LoraConfig, get_peft_model

PHASES = ("serve_backbone", "serve_last_head", "replay_backbone",
          "training_head_loss", "backward", "optimizer")


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--revision", default="main", help="Prefer a pinned Hugging Face commit")
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 2048])
    p.add_argument("--seconds", type=float, default=420, help="Shared hot-cache wall budget")
    p.add_argument("--block-seconds", type=float, default=5, help="Target seconds per arm block")
    p.add_argument("--repeats", type=int, default=3, help="Minimum planned pairs per length")
    p.add_argument("--max-block-steps", type=int, default=256)
    p.add_argument("--warmup", type=int, default=3, help="Updates per arm and length")
    p.add_argument("--check-length", type=int, default=64)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    p.add_argument("--output", default="pilot-results.json")
    p.add_argument("--smoke", action="store_true", help="Tiny random CPU Qwen, no download")
    a = p.parse_args()
    if (min(a.lengths) < 2 or a.seconds <= 0 or a.block_seconds <= 0
            or min(a.repeats, a.max_block_steps, a.warmup, a.rank) < 1
            or a.check_length < 2 or len(set(a.lengths)) != len(a.lengths)):
        p.error("Positive budgets/counts, unique lengths >= 2 and check-length >= 2 required")
    if a.smoke:
        a.lengths = [16, 32]
        a.check_length = 16
        a.seconds = min(a.seconds, 3)
        a.block_seconds = min(a.block_seconds, .2)
        a.max_block_steps = min(a.max_block_steps, 4)
        a.warmup = 1
    return a


def build_model(a, dtype, device):
    torch.manual_seed(a.seed)
    if a.smoke:
        config = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, max_position_embeddings=4096,
                            attention_dropout=0.0, bos_token_id=1, eos_token_id=2,
                            pad_token_id=0, tie_word_embeddings=True)
        model = AutoModelForCausalLM.from_config(config, torch_dtype=dtype,
                                               attn_implementation=a.attn_implementation)
    else:
        config = AutoConfig.from_pretrained(a.model, revision=a.revision)
        if config.model_type != "qwen2":
            raise ValueError("This pilot explicitly supports the Qwen2/Qwen2.5 architecture")
        config.attention_dropout = 0.0
        model = AutoModelForCausalLM.from_pretrained(
            a.model, revision=a.revision, config=config, torch_dtype=dtype,
            attn_implementation=a.attn_implementation)
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2*a.rank, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    # PEFT's FP32 trainable adapters are deliberate, including in BF16 timing.
    model.to(device)
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert "lora_" in name, name
            param.data = param.data.float()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    model.train()
    model.config.use_cache = False
    return model


def parameters(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def initial_state(model):
    return {n: p.detach().cpu().clone() for n, p in parameters(model).items()}


def reset(model, initial, a):
    with torch.no_grad():
        for name, param in parameters(model).items():
            param.copy_(initial[name])
    model.zero_grad(set_to_none=True)
    # A fresh optimizer means identical empty moments and step counters per block.
    return torch.optim.AdamW(parameters(model).values(), lr=a.lr, betas=(.9, .999),
                             eps=1e-8, weight_decay=0.0, foreach=False, fused=False)


def inputs(model, length, a, device):
    # Exactly three fixed, synthetic prompts, cycled identically in every arm.
    specials = set()
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        value = getattr(model.config, key, None)
        specials.update(value if isinstance(value, list) else [value])
    # Qwen added special tokens occupy the high end; restrict pretrained sampling
    # to the base ordinary-token range, also excluding configured special IDs.
    ceiling = min(model.config.vocab_size, 151643) if not a.smoke else 128
    allowed = torch.tensor([i for i in range(ceiling) if i not in specials])
    gen = torch.Generator().manual_seed(a.seed + length)
    tokens = allowed[torch.randint(len(allowed), (3, 1, length), generator=gen)]
    return list(tokens.to(device).unbind(0))


class Phases:
    def __init__(self, cuda):
        self.cuda = cuda
        self.records = []

    def run(self, name, fn):
        if self.cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            result = fn()
            end.record()
        else:
            start = time.perf_counter()
            result = fn()
            end = time.perf_counter()
        self.records.append((name, start, end))
        return result

    def totals(self):
        result = {name: 0.0 for name in PHASES}
        for name, start, end in self.records:
            result[name] += start.elapsed_time(end) if self.cuda else 1000*(end-start)
        return result


def update(model, optimizer, ids, arm, phases=None, audit=False):
    run = phases.run if phases else lambda name, fn: fn()
    base = model.get_base_model()
    optimizer.zero_grad(set_to_none=True)

    def backbone():
        return base.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state

    with torch.no_grad() if arm == "replay" else nullcontext():
        hidden = run("serve_backbone", backbone)
    # A genuine last-position serving head; no full-vocabulary head on all
    # positions until the common training loss. No KV cache or generation here.
    with torch.no_grad():
        served = run("serve_last_head", lambda: base.lm_head(hidden[:, -1:, :]))
    if arm == "replay":
        del hidden
        hidden = run("replay_backbone", backbone)

    def loss_fn():
        logits = base.lm_head(hidden[:, :-1, :]).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                               ids[:, 1:].reshape(-1))

    loss = run("training_head_loss", loss_fn)
    run("backward", loss.backward)
    snapshot = {}
    if audit:
        snapshot["loss"] = loss.detach().cpu().clone()
        snapshot["served_logits"] = served.detach().cpu().clone()
        for name, param in parameters(model).items():
            assert param.grad is not None, name
            snapshot["gradient/"+name] = param.grad.detach().cpu().clone()
    run("optimizer", optimizer.step)
    if audit:
        for name, param in parameters(model).items():
            snapshot["adapter/"+name] = param.detach().cpu().clone()
            for key, value in optimizer.state[param].items():
                snapshot["optimizer/"+name+"/"+key] = (
                    value.detach().cpu().clone() if torch.is_tensor(value)
                    else torch.tensor(value))
    return snapshot


def check(model, a, device, label):
    initial = initial_state(model)
    prompts = inputs(model, a.check_length, a, device)
    traces = {}
    for arm in ("replay", "reuse"):
        optimizer = reset(model, initial, a)
        traces[arm] = [update(model, optimizer, ids, arm, audit=True) for ids in prompts]
    atol, rtol = ((1e-6, 1e-5) if label == "float32" else (5e-3, 5e-2))
    report = {"precision": label, "steps": 3, "length": a.check_length,
              "atol": atol, "rtol": rtol, "passed": True, "comparisons": []}
    for step, (left, right) in enumerate(zip(traces["replay"], traces["reuse"]), 1):
        assert left.keys() == right.keys()
        for name in left:
            x, y = left[name].double(), right[name].double()
            diff = (x-y).abs()
            finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
            passed = finite and bool(torch.all(diff <= atol + rtol*y.abs()))
            if name.endswith("/step"):
                passed = passed and bool(torch.equal(x, y))
            item = {"step": step, "tensor": name, "shape": list(x.shape),
                    "max_abs_diff": float(diff.max()) if finite else None,
                    "max_relative_diff": float((diff / y.abs().clamp_min(1e-12)).max()) if finite else None,
                    "max_tolerance_ratio": float((diff / (atol+rtol*y.abs())).max()) if finite else None,
                    "finite": finite, "passed": passed}
            if name == "loss":
                item.update(replay=float(x) if torch.isfinite(x) else None,
                            reuse=float(y) if torch.isfinite(y) else None)
            report["comparisons"].append(item)
            report["passed"] &= passed
    reset(model, initial, a)
    return report


def block(model, initial, prompts, arm, steps, a, device):
    optimizer = reset(model, initial, a)
    cuda = device.type == "cuda"
    phases = Phases(cuda)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = {"allocated": torch.cuda.memory_allocated(),
                    "reserved": torch.cuda.memory_reserved()}
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    else:
        baseline = None
    wall_start = time.perf_counter()
    if cuda:
        start.record()
    for step in range(steps):
        update(model, optimizer, prompts[step % len(prompts)], arm, phases)
    if cuda:
        end.record()
        end.synchronize()  # Only timing synchronization inside an arm: its boundary.
    wall_ms = 1000*(time.perf_counter()-wall_start)
    return {"arm": arm, "steps": steps, "wall_ms": wall_ms,
            "cuda_ms": start.elapsed_time(end) if cuda else None,
            "phase_ms": phases.totals(), "memory_baseline_bytes": baseline,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None}


def summarize(blocks, lengths):
    result = []
    for length in lengths:
        pairs = [b for b in blocks if b["length"] == length]
        summary = {"length": length, "pairs": len(pairs)}
        for clock in ("wall_ms", "cuda_ms"):
            valid = [p for p in pairs if p["replay"][clock] is not None]
            if not valid:
                continue
            for arm in ("replay", "reuse"):
                summary[arm+"_median_"+clock+"_per_update"] = statistics.median(
                    p[arm][clock]/p[arm]["steps"] for p in valid)
            summary["median_paired_replay_over_reuse_"+clock] = statistics.median(
                p["replay"][clock]/p["reuse"][clock] for p in valid)
        for arm in ("replay", "reuse"):
            if pairs:
                summary[arm+"_median_phase_ms_per_update"] = {
                    phase: statistics.median(p[arm]["phase_ms"][phase]/p[arm]["steps"]
                                             for p in pairs) for phase in PHASES}
                for kind in ("allocated", "reserved"):
                    values = [p[arm]["peak_"+kind+"_bytes"] for p in pairs
                              if p[arm]["peak_"+kind+"_bytes"] is not None]
                    summary[arm+"_median_peak_"+kind+"_bytes"] = (
                        statistics.median(values) if values else None)
        result.append(summary)
    return result


def main():
    a = arguments()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if a.smoke:
        torch.set_num_threads(1)
    device = torch.device("cpu" if a.smoke else "cuda")
    if not a.smoke and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("GPU run requires CUDA and BF16 support; use --smoke for CPU")
    report = {"arguments": vars(a).copy(), "metadata": {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "peft": peft.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory
                           if device.type == "cuda" else None,
        "tf32": False, "deterministic_algorithms": True, "dropout": 0,
        "adapter_dtype": "float32", "optimizer": "AdamW, FP32 moments, foreach=False",
        "input_kind": "three deterministic synthetic token prompts per length, batch=1",
        "timing_backbone_dtype": "float32" if a.smoke else "bfloat16",
        "attention": a.attn_implementation,
        "serving": "backbone without KV cache + last-position head, no sampling",
        "loss": "mean shifted prompt next-token cross entropy; full shifted head, FP32 logits",
        "budget_scope": "measurement scheduling wall time; excludes load/check/warmup",
        "memory_scope": "absolute process allocator peaks, includes frozen weights",
    }, "correctness": [], "blocks": []}

    def save():
        Path(a.output).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    model = build_model(a, torch.float32, device)
    resolved = getattr(model.config, "_commit_hash", None)
    report["metadata"]["resolved_model_revision"] = resolved
    report["metadata"]["model_config"] = model.config.to_dict()
    # Pin the timing load to the exact resolved checkpoint, even if main moves.
    if resolved:
        a.revision = resolved
    report["metadata"]["trainable_parameters"] = sum(p.numel() for p in parameters(model).values())
    report["metadata"]["total_parameters"] = sum(p.numel() for p in model.parameters())
    report["correctness"].append(check(model, a, device, "float32"))
    save()
    assert report["correctness"][-1]["passed"], "FP32 correctness failed; see JSON"
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model = build_model(a, torch.float32 if a.smoke else torch.bfloat16, device)
    if not a.smoke:
        report["correctness"].append(check(model, a, device, "bfloat16"))
        save()
        assert report["correctness"][-1]["passed"], "BF16 correctness failed; see JSON"
    else:
        report["metadata"]["bf16_check"] = "not run: CPU smoke only"
    initial = initial_state(model)
    prompts = {length: inputs(model, length, a, device) for length in a.lengths}
    estimates, warmups = {}, []
    for length in a.lengths:
        estimates[length] = {}
        for arm in ("replay", "reuse"):
            b = block(model, initial, prompts[length], arm, a.warmup, a, device)
            estimates[length][arm] = b["wall_ms"] / (1000*a.warmup)
            warmups.append({"length": length, **b})
    report["warmup_blocks"] = warmups
    start = time.perf_counter()
    # Round-robin lengths; alternate AB/BA within EACH length, including when
    # the number of lengths is even. Both arms always execute equal update counts.
    counts = {length: 0 for length in a.lengths}
    while True:
        pair = len(report["blocks"])
        remaining = a.seconds - (time.perf_counter()-start)
        length = a.lengths[pair % len(a.lengths)]
        estimate = sum(estimates[length].values())
        if remaining < estimate * 1.15:
            break
        minimum_pairs_left = max(1, a.repeats*len(a.lengths)-pair)
        target = min(2*a.block_seconds, remaining/minimum_pairs_left)
        steps = max(1, min(a.max_block_steps, int(.9*target/estimate)))
        order = ["replay", "reuse"] if counts[length] % 2 == 0 else ["reuse", "replay"]
        entry = {"pair": pair, "length": length, "repeat": counts[length], "order": order}
        for arm in order:
            entry[arm] = block(model, initial, prompts[length], arm, steps, a, device)
            estimates[length][arm] = entry[arm]["wall_ms"]/(1000*steps)
        report["blocks"].append(entry)
        counts[length] += 1
    elapsed = time.perf_counter()-start
    report["measurement_wall_seconds"] = elapsed
    report["budget_overrun_seconds"] = max(0, elapsed-a.seconds)
    report["completed_pairs_per_length"] = counts
    report["minimum_repeats_met"] = all(n >= a.repeats for n in counts.values())
    report["summary"] = summarize(report["blocks"], a.lengths)
    report["measured_arm_wall_seconds"] = sum(
        p[arm]["wall_ms"]/1000 for p in report["blocks"] for arm in ("replay", "reuse"))
    save()
    print(json.dumps({"output": a.output, "correctness_passed": True,
                      "measurement_wall_seconds": elapsed, "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
