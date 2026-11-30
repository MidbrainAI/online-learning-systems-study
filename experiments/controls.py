#!/usr/bin/env python3
"""Exact trajectory, instrumentation and profiler controls for unchanged pilot.py."""
import argparse
import gc
import hashlib
import json
import os
import platform
import threading
import time
from pathlib import Path

import pilot
import torch


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B')
    p.add_argument('--revision', default='8faed761d45a263340a0528343f099c05c9a4323')
    p.add_argument('--lengths', type=int, nargs='+', default=[256, 1024, 2048])
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--memory-cap-gib', type=float, default=20)
    p.add_argument('--seed', type=int, default=1729)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--attn-implementation', choices=['sdpa', 'eager'], default='sdpa')
    p.add_argument('--output', default='controls-results.json')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if (not 0 < a.seconds <= 300 or not a.memory_cap_gib > 0 or a.rank < 1
            or not a.lr > 0 or min(a.lengths) < 2
            or len(set(a.lengths)) != len(a.lengths)):
        p.error('Require seconds in (0,300], positive cap/rank/lr, unique lengths >=2')
    return a


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().reshape(-1)
                          .view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(left, right):
    if left.keys() != right.keys():
        raise RuntimeError('Snapshot keys differ')
    rows = []
    for name, x in left.items():
        y = right[name]
        finite = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        d = (x.double() - y.double()).abs()
        hx, hy = digest(x), digest(y)
        rows.append(dict(tensor=name, shape=list(x.shape), dtype=str(x.dtype),
                         finite=finite, exact_equal=bool(torch.equal(x, y)),
                         replay_sha256=hx, reuse_sha256=hy,
                         passed=finite and hx == hy and torch.equal(x, y),
                         max_abs_diff=float(d.max()) if finite else None,
                         max_relative_diff=float((d / y.double().abs().clamp_min(1e-300)).max())
                         if finite else None))
        if name == 'loss':
            rows[-1].update(replay=float(x) if finite else None,
                            reuse=float(y) if finite else None)
    return rows


def reseed(a):
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def finite_model(model):
    # Outside timing; scan frozen tensors too, without a model-sized copy.
    return all(bool(torch.isfinite(t).all()) for t in
               list(model.parameters()) + list(model.buffers()))


def trajectory(model, initial, prompts, a, record, save):
    traces = []
    reseed(a)
    opt = pilot.reset(model, initial, a)
    for i in range(6):
        traces.append(pilot.update(model, opt, prompts[i % 3], 'replay', audit=True))
        record['replay_steps_completed'] = i + 1
        save()
    record['replay_model_finite'] = finite_model(model)
    reseed(a)
    opt = pilot.reset(model, initial, a)
    record['updates'] = []
    for i in range(6):
        other = pilot.update(model, opt, prompts[i % 3], 'reuse', audit=True)
        rows = compare(traces[i], other)
        record['updates'].append(dict(step=i + 1, passed=all(r['passed'] for r in rows),
                                      comparisons=rows))
        save()
    record['reuse_model_finite'] = finite_model(model)
    record['passed'] = (record['replay_model_finite'] and record['reuse_model_finite']
                        and all(s['passed'] for s in record['updates']))
    record.update(atol=0, rtol=0, steps=6)


def wall_block(model, initial, prompts, a, device, arm, instrumented, steps):
    reseed(a)
    opt = pilot.reset(model, initial, a)
    phases = pilot.Phases(device.type == 'cuda') if instrumented else None
    sync(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(steps):
        pilot.update(model, opt, prompts[i % 3], arm, phases=phases)
    sync(device)
    elapsed = time.perf_counter() - start
    return dict(arm=arm, instrumented=instrumented, steps=steps, wall_seconds=elapsed,
                phase_ms=phases.totals() if phases else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else None)


def profile_arm(model, initial, prompts, a, device, arm, trace):
    reseed(a)
    opt = pilot.reset(model, initial, a)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    summaries = []

    def ready(prof):
        prof.export_chrome_trace(str(trace))
        events = list(prof.events())  # Not key_averages or recursive CPU device totals.
        # DeviceType.CUDA also includes GPU annotation ranges, double-counting
        # kernels and including idle gaps. Keep this filter self-contained so
        # remote controls uploads do not require the offline analyzer.
        trace_events = json.loads(trace.read_text())['traceEvents']
        cuda = [e for e in trace_events if e.get('ph') == 'X'
                and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
        cpu = [e for e in events if e.device_type == torch.autograd.DeviceType.CPU]
        summaries.append(dict(trace=str(trace), cuda_activity_events=len(cuda),
                              cuda_activity_duration_us=sum(e['dur'] for e in cuda),
                              cpu_events=len(cpu), cpu_self_duration_us=sum(e.self_cpu_time_total for e in cpu),
                              cuda_event_names=sorted(set(e['name'] for e in cuda)),
                              interpretation='Sum of raw Chrome X events in kernel/gpu_memcpy/gpu_memset; '
                              'excludes GPU annotations. Activity intervals may overlap; '
                              'not elapsed time, occupancy, or recursive CPU-attributed CUDA totals. '
                              'CPU self durations may overlap across threads. Zero CUDA events is missing evidence.'))

    sync(device)
    start = time.perf_counter()
    with torch.profiler.profile(activities=activities,
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            on_trace_ready=ready, record_shapes=False, profile_memory=False,
            with_stack=False) as prof:
        for i in range(5):
            pilot.update(model, opt, prompts[i % 3], arm)
            prof.step()
    sync(device)
    return dict(arm=arm, active_steps=3, preceding_steps=2,
                passed=bool(summaries) and (device.type != 'cuda' or
                       all(s['cuda_activity_events'] > 0 for s in summaries)),
                wall_including_export_seconds=time.perf_counter() - start, samples=summaries)


def main():
    a = arguments()
    if a.smoke:
        torch.set_num_threads(1)
    device = torch.device('cpu' if a.smoke else 'cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    output = Path(a.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(arguments=vars(a), status='loading', conditions=[], metadata=dict(
        python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
        transformers=pilot.transformers.__version__, peft=pilot.peft.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        torch_threads=torch.get_num_threads(), omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
        deterministic_algorithms=True, tf32=False,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__), Path(pilot.__file__))},
        optimizer='pilot.reset: AdamW, FP32 adapters/moments, no fused/foreach',
        budget_scope='All work after single FP32 load: checks, conversion, warmups, timing, profiling, saves',
        retention_stress='omitted: no stale-version updates introduced'))
    lock = threading.RLock()

    def save():
        with lock:
            tmp = output.with_suffix(output.suffix + '.tmp')
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            tmp.replace(output)

    save()
    if device.type == 'cuda':
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requires CUDA BF16; --smoke uses CPU')
        total = torch.cuda.get_device_properties(0).total_memory
        cap = min(a.memory_cap_gib * 2**30, total * .95)
        torch.cuda.set_per_process_memory_fraction(cap / total)
        report['metadata'].update(gpu=torch.cuda.get_device_name(), total_bytes=total,
                                  allocator_cap_bytes=int(cap))
    load_start = time.perf_counter()
    try:
        model = pilot.build_model(a, torch.float32, device)
    except Exception as e:
        report.update(status='load_failed', error=repr(e))
        save()
        raise
    report['metadata'].update(load_seconds=time.perf_counter() - load_start,
                              resolved_revision=getattr(model.config, '_commit_hash', None),
                              config=model.config.to_dict())
    initial = pilot.initial_state(model)
    report['metadata']['initial_adapter_sha256'] = {n: digest(t) for n, t in initial.items()}
    start = time.perf_counter()
    report['status'] = 'running'
    save()

    def expired():
        # Kill even if the main thread is blocked in a device operation. The external
        # timeout is still required to bound imports/loading or a stuck interpreter.
        report.update(status='measurement_timeout', elapsed_seconds=time.perf_counter() - start)
        save()
        os._exit(124)

    timer = threading.Timer(a.seconds, expired)
    timer.daemon = True
    timer.start()

    def condition(kind, dtype, length, fn, **extra):
        entry = dict(kind=kind, dtype=dtype, length=length, status='running', **extra)
        report['conditions'].append(entry)
        save()
        t = time.perf_counter()
        try:
            fn(entry)
            entry['status'] = 'failed' if entry.get('passed') is False else 'completed'
        except torch.OutOfMemoryError as e:
            entry.update(status='oom', passed=False, error=str(e))
        except Exception as e:
            entry.update(status='error', passed=False, error=repr(e))
        finally:
            entry['elapsed_seconds'] = time.perf_counter() - t
            model.zero_grad(set_to_none=True)
            gc.collect()
            # Preserve hot allocator between successful conditions, release after OOM.
            if entry['status'] == 'oom' and device.type == 'cuda':
                torch.cuda.empty_cache()
            save()
        return entry

    try:
        for dtype in ('float32', 'bfloat16'):
            if dtype == 'bfloat16':
                model.to(dtype=torch.bfloat16)
                for param in pilot.parameters(model).values():
                    param.data = param.data.float()
                pilot.reset(model, initial, a)
            for length in a.lengths:
                condition('exact_trajectory', dtype, length,
                          lambda r: trajectory(model, initial, pilot.inputs(model, length, a, device), a, r, save))
        # BF16 backbone + FP32 adapters, as in the actual pilot timing path.
        valid = {r['length'] for r in report['conditions'] if r['dtype'] == 'bfloat16'
                 and r.get('passed') is True}
        for length in a.lengths:
            if length not in valid:
                report['conditions'].append(dict(kind='timing', length=length,
                    status='skipped', reason='BF16 exact trajectory did not pass'))
                save()
                continue
            prompts = pilot.inputs(model, length, a, device)
            for arm in ('replay', 'reuse'):
                condition('warmup', 'bfloat16', length,
                          lambda r: r.update(wall_block(model, initial, prompts, a, device, arm, False, 2)))
            for pair in range(3):
                arms = ('replay', 'reuse') if pair % 2 == 0 else ('reuse', 'replay')
                modes = (False, True) if pair % 2 == 0 else (True, False)
                for mode in modes:
                    for arm in arms:
                        condition('wall', 'bfloat16', length,
                                  lambda r: r.update(wall_block(model, initial, prompts, a, device, arm, mode, 8)),
                                  pair=pair, arm=arm, instrumented=mode)
        profile_length = a.lengths[0] if a.smoke else 1024
        if profile_length in valid:
            prompts = pilot.inputs(model, profile_length, a, device)
            for arm in ('replay', 'reuse'):
                trace = output.with_name(output.stem + f'-{arm}-trace.json')
                condition('profiler', 'bfloat16', profile_length,
                          lambda r: r.update(profile_arm(model, initial, prompts, a, device, arm, trace)))
        else:
            report['conditions'].append(dict(kind='profiler', length=profile_length,
                status='skipped', reason='Profile length absent or BF16 exact check failed'))
        report['status'] = ('completed' if all(r['status'] == 'completed' for r in report['conditions'])
                            else 'incomplete_or_failed')
    finally:
        report['elapsed_seconds'] = time.perf_counter() - start
        save()
        timer.cancel()
    print(json.dumps(dict(output=str(output), status=report['status'])))
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
