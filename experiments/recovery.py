#!/usr/bin/env python3
"""Fresh-process verification of completed deployment checkpoints (trusted files)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import deployment as d


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(checkpoint, names):
    """Map serialized optimizer IDs by parameter-group order, without loading it."""
    opt = checkpoint["optimizer"]
    require(len(opt["param_groups"]) == 1, "expected deployment's single AdamW group")
    ids = opt["param_groups"][0]["params"]
    require(len(ids) == len(names) and len(set(ids)) == len(ids), "optimizer parameter mapping")
    require(set(opt["state"]) == set(ids), "missing/extra optimizer state")
    require(set(checkpoint["adapter"]) == set(names), "adapter parameter mapping")
    state = {"adapter/" + n: v for n, v in checkpoint["adapter"].items()}
    for name, pid in zip(names, ids):
        values = opt["state"][pid]
        require(set(values) == {"step", "exp_avg", "exp_avg_sq"}, "unexpected AdamW state")
        state.update({"optimizer/" + name + "/" + k: v for k, v in values.items()})
    state["loss"] = checkpoint["loss"]
    return state


def compare(reference, actual):
    result = d.compare(reference, actual)
    result.update(reference_sha256=d.digest(reference), actual_sha256=d.digest(actual))
    result["passed"] &= result["reference_sha256"] == result["actual_sha256"]
    return result


def rng(checkpoint, engine):
    reference = {"cpu": checkpoint["rng_cpu"]}
    actual = {"cpu": d.torch.get_rng_state()}
    current = d.torch.cuda.get_rng_state_all() if engine.device.type == "cuda" else []
    require(len(current) == len(checkpoint["rng_cuda"]), "CUDA RNG device count differs")
    reference.update({f"cuda/{i}": t for i, t in enumerate(checkpoint["rng_cuda"])})
    actual.update({f"cuda/{i}": t for i, t in enumerate(current)})
    return compare(reference, actual)


def worker(case):
    directory = Path(case["checkpoint_directory"])
    paths = [directory / f"checkpoint-{i:04d}.pt" for i in (3, 4)]
    before, after = [d.unpack(p.read_bytes()) for p in paths]
    identity = before["identity"]
    require(identity == after["identity"], "checkpoint identities differ")
    require(identity["model"] == "Qwen/Qwen2.5-1.5B" and identity["revision"] == d.REVISION,
            "model/revision is not pinned deployment identity")
    require(before["log_index"] == 3 and after["log_index"] == 4, "checkpoint versions must be 3/4")
    require(identity["backbone_dtype"] == ("torch.float32" if identity["smoke"] else "torch.bfloat16"),
            "unexpected precision")
    a = argparse.Namespace(**{k: identity[k] for k in
                             ("model", "revision", "smoke", "seed", "lr", "rank", "threads")})
    a.attn_implementation = identity["attention"]
    # Recovery is an untimed correctness check. This serving configuration is
    # not part of checkpoint identity, but Engine.serve requires it.
    a.audit_mode = "full"
    a.reuse_ttl_seconds = None
    a.decode_backend = before.get("decode_backend", "dynamic")
    engine = d.Engine(a)
    require(engine.identity() == identity, "fresh Engine identity differs from checkpoint")
    require(identity == case["expected_identity"], "completed report identity differs")
    names = list(d.pilot.parameters(engine.model))
    reference3, reference4 = canonical(before, names), canonical(after, names)
    engine.apply(before["adapter"])
    engine.optimizer.load_state_dict(before["optimizer"])
    engine.version = before["log_index"]
    engine.loss = before["loss"].to(engine.device)
    d.torch.set_rng_state(before["rng_cpu"])
    if engine.device.type == "cuda":
        d.torch.cuda.set_rng_state_all(before["rng_cuda"])
    restored = compare(reference3, engine.audit())
    restored_rng = rng(before, engine)
    # Verify hyperparameters too: state_dict loading must preserve the full group.
    require(engine.optimizer.state_dict()["param_groups"] == before["optimizer"]["param_groups"],
            "restored optimizer groups differ")
    ids = d.pilot.inputs(engine.model, case["length"], a, engine.device)[3 % 3]
    require(ids.cpu().tolist()[0] == case["tokens"], "index-4 tokens differ from cyclic prompt 0")
    response = {"checked": False, "reason": "no stored reference output"}
    step = case.get("step")
    if step and "output_tokens" in step:
        expected = d.torch.tensor([step["output_tokens"]], dtype=d.torch.long)
        forced = expected if case["continuation"] == "fixed" and case["arm"] != "local_replay" else None
        engine.prepare_decoder(ids, len(step["output_tokens"]))
        _, output, _, _ = engine.serve(ids, len(step["output_tokens"]), False, forced)
        response = {"checked": True, "mode": "forced" if forced is not None else "greedy",
                    **compare({"tokens": expected}, {"tokens": output})}
        if "output_sha256" in step:
            response["stored_sha256_matches"] = d.digest({"tokens": output}) == step["output_sha256"]
            response["passed"] &= response["stored_sha256_matches"]
    engine.train(ids)  # Recompute: no graph survives the process boundary.
    advanced = compare(reference4, engine.audit())
    advanced_rng = rng(after, engine)
    groups_match = engine.optimizer.state_dict()["param_groups"] == after["optimizer"]["param_groups"]
    versions = {"restored": before["log_index"], "actual_next": engine.version,
                "expected_next": after["log_index"], "passed": engine.version == 4}
    return {"passed": all(x["passed"] for x in (restored, restored_rng, advanced, advanced_rng, versions))
                       and groups_match and response.get("passed", True),
            "metadata": engine.metadata(), "checkpoint_identity": identity,
            "checkpoint_sha256": {p.name: sha(p) for p in paths},
            "restored": restored, "restored_rng": restored_rng, "next_update": advanced,
            "next_rng": advanced_rng, "versions": versions, "optimizer_groups_match": groups_match,
            "response": response, "gradient_comparison": "not stored in deployment checkpoints"}


def discover(root, maximum):
    # Only the explicitly supplied output tree is traversed; no source/model searches.
    reports = sorted(root.glob("**/report.json"))
    checkpoints = {}
    for path in root.glob("**/checkpoint-0003.pt"):
        checkpoints.setdefault(path.parent.name, []).append(path.parent)
    cases, errors, seen = [], [], set()
    for path in reports:
        report = load(path)
        if "conditions" not in report or "local" not in report:
            continue
        if not report.get("complete"):
            errors.append(f"incomplete deployment report: {path}")
            continue
        for condition in report["conditions"]:
            for arm, record in condition["arms"].items():
                key = (condition["length"], arm)
                if key in seen or (maximum and len(cases) >= maximum):
                    continue
                seen.add(key)
                try:
                    require(arm in d.ARMS, f"unknown arm {arm}")
                    steps = record["steps"]
                    require(len(steps) == report["arguments"]["steps"], "condition did not finish prescribed steps")
                    run = record["run"]
                    require(Path(run).name == run, "invalid run path")
                    choices = checkpoints.get(run, [])
                    if arm != "separate":
                        choices = [p for p in choices if p == path.parent / run]
                    require(len(choices) == 1, f"expected one checkpoint-0003 for {run}, found {len(choices)}")
                    directory = choices[0]
                    require((directory / "checkpoint-0004.pt").is_file(), f"missing checkpoint-0004: {directory}")
                    entries = [json.loads(line) for line in (directory / "tokens.jsonl").read_text().splitlines()]
                    require([e["index"] for e in entries] == list(range(1, len(entries) + 1)), "noncontiguous token log")
                    fourth = [e for e in entries if e["index"] == 4]
                    require(len(fourth) == 1, "missing/duplicate index-4 token entry")
                    tokens = fourth[0]["tokens"]
                    require(all(type(t) is int for t in tokens), "noninteger tokens")
                    require(len(tokens) == condition["length"], "logged length differs from condition")
                    next_steps = [s for s in steps if s["index"] == 4]
                    require(len(next_steps) == 1, "missing/duplicate completed step 4")
                    cases.append({"arm": arm, "length": len(tokens), "tokens": tokens,
                                  "checkpoint_directory": str(directory), "report": str(path),
                                  "report_sha256": sha(path), "step": next_steps[0],
                                  "continuation": report["arguments"]["continuation"],
                                  "expected_identity": report["peer" if arm == "separate" else "local"]["identity"]})
                except Exception as exc:
                    errors.append(f"{path}, {key}: {exc}")
    if not cases:
        errors.append("no completed checkpoint-0003/0004 cases discovered")
    return cases, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Output tree containing completed client reports and trainer runs")
    parser.add_argument("--output", type=Path, help="New JSON evidence file")
    parser.add_argument("--max-cases", "--maxcases", type=int, default=0, help="0: first case per length/arm; otherwise cap")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    process = {"pid": os.getpid(), "ppid": os.getppid(), "started_unix_seconds": time.time(),
               "hostname": platform.node(), "python": sys.version, "executable": sys.executable}
    if args.worker:
        try:
            result = worker(json.load(sys.stdin))
        except Exception:
            result = {"passed": False, "error": traceback.format_exc()}
        print(json.dumps({"process": process, **result}, allow_nan=False))
        return 0 if result["passed"] else 1
    if not args.root or not args.output or args.max_cases < 0:
        parser.error("--root and --output required; --max-cases must be >= 0")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("output must be a new file in an existing directory")
    result = {"passed": False, "coordinator": process, "root": str(args.root.resolve()),
              "scope": "fresh process, surviving persistent filesystem/EBS; no host loss or interrupted-write injection",
              "write_protocol": "deployment.atomic: flush + fsync(file), replace, fsync(parent); token log flush/fsync + directory fsync",
              "fsync_evidence": "source protocol, not syscall tracing or physical-storage durability measurement",
              "source_sha256": {p.name: sha(p) for p in (Path(__file__), Path(d.__file__), Path(d.pilot.__file__))},
              "policy": "finite exact equality and matching hashes; atol=rtol=0", "max_cases": args.max_cases,
              "cases": [], "errors": []}
    try:
        require(args.root.is_dir(), "root does not exist")
        cases, result["errors"] = discover(args.root.resolve(), args.max_cases)
        for case in cases:
            child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"],
                                   input=json.dumps(case), text=True, capture_output=True)
            try:
                evidence = json.loads(child.stdout)
                evidence["fresh_process"] = evidence["process"]["pid"] != os.getpid() and evidence["process"]["ppid"] == os.getpid()
                evidence["passed"] &= evidence["fresh_process"] and child.returncode == 0
            except Exception:
                evidence = {"passed": False, "error": "worker failed to emit JSON", "stdout": child.stdout}
            result["cases"].append({"case": case, "returncode": child.returncode,
                                    "stderr": child.stderr, **evidence})
        result["passed"] = bool(result["cases"]) and not result["errors"] and all(c["passed"] for c in result["cases"])
    except Exception:
        result["errors"].append(traceback.format_exc())
    d.json_save(args.output, result)
    print(json.dumps({"passed": result["passed"], "cases": len(result["cases"]), "output": str(args.output)}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
