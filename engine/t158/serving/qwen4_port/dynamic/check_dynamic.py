"""TASK-158 diagnostic baseline, CPU reproduction gate and single-kernel device gate."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

from geometry import verify_root
from reference import UNITS, fingerprint, make_case

HERE = Path(__file__).resolve().parent
TASK = Path('/root/ksh/handoff/serving/task158')
BUNDLE = HERE.parents[2]
ROOT = TASK.parent / 'task114/code_c98w5'
HARNESS = Path('/root/ksh/tools/harness')
THREADS = 1


def source_key():
    files = [p for p in HERE.glob('*.py') if not p.name.startswith('test_') or p.name.endswith('_ref.py')]
    files.extend(HERE.parent / 'engine' / n for n in ('batch_engine_a.py', 's2_scheduler.py', 'sampling.py', 'state.py'))
    files.extend(HERE.parents[1] / 'fbxk/fbxk' / n for n in ('__init__.py', 'scheduler.py'))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(HERE.parents[1])).encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def baseline(record, targets=UNITS):
    import torch
    torch.set_num_threads(THREADS)
    cases = {}
    for unit in targets:
        record('cpu_start', unit=unit)
        args, expected = make_case(unit)
        cases[unit] = {'inputs_sha256': fingerprint(dict(enumerate(args))), 'sha256': fingerprint(expected),
                       'outputs': {k: [str(t.dtype), *t.shape] for k, t in expected.items()}}
        del args, expected
        record('cpu_done', unit=unit, **cases[unit])
    return {'source': source_key(), 'cases': cases}


def write_new(path, data):
    text = json.dumps(data, allow_nan=False, indent=2, sort_keys=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(text + '\n')


def check_job(mode, meta, env, pgid):
    expected = 'none' if mode == 'g1' else 'npu4,npu5'
    if not (env.get('JOB_TASK') == meta['task'] == 'TASK-158' and env.get('JOB_NPU') == meta['npu'] == expected
            and env.get('JOB_DIR') == meta['dir'] and env.get('JOB_NAME') == meta['name']
            and meta['pgid'] == pgid == meta['supervisor_pid'] and meta['status'] == 'running'
            and meta['rss_cap_kb'] == 24 * 1024**2 and 0 < (meta['timeout_s'] or 0) <= 300):
        raise ValueError('requires a matching TASK-158 job, 24 GiB cap, limit <= 5 minutes')


def check_prior(prior, unit, pinned):
    if not (prior['status'] == 'PASS' and prior['unit'] == unit and prior['gate'] == 'g1'
            and prior['source'] == pinned['source'] and prior['case'] == pinned['cases'][unit]):
        raise ValueError(f'{unit}: missing or stale CPU gate')


def gate_name(unit, source):
    # A revised fixture cannot consume or overwrite evidence from another bundle.
    return f'dyn_{unit}_{source[:16]}'


def publish(gate, unit, source, details):
    name = gate_name(unit, source)
    artifact = f'out/{gate}_{name}.json'
    data = dict(gate=gate, unit=unit, source=source, job=os.environ['JOB_DIR'], **details)
    write_new(TASK / artifact, data)
    subprocess.run([sys.executable, '-B', str(HARNESS / 'status.py'), 'set-gate', '--task-dir', str(TASK),
                    '--gate', gate, '--name', name, '--status', data['status'], '--artifact', artifact], check=True)
    with (TASK / 'REVIEW_REQ.md').open('a', encoding='utf-8') as out:
        out.write(f"- {gate} {name}: {data['status']} ({artifact})\n")


def execute(mode, unit):
    job = Path(os.environ['JOB_DIR'])
    check_job(mode, json.loads((job / 'meta.json').read_text()), os.environ, os.getpgrp())
    source = source_key()
    if BUNDLE not in (TASK, TASK / 'revisions' / source) or HERE != BUNDLE / 'serving/qwen4_port/dynamic':
        raise ValueError('unexpected task location')
    name = gate_name(unit, source) if unit else 'dyn_cpu'
    subprocess.run([sys.executable, '-B', str(HARNESS / 'preflight.py'), '--task-dir', str(TASK),
                    '--mode', 'selftest' if mode == 'g1' else 'g2', '--name', name], check=True)
    verify_root(ROOT)
    pinned = json.loads((BUNDLE / 'dynamic_cpu.json').read_text())
    if pinned['source'] != source or set(pinned['cases']) != set(UNITS):
        raise ValueError('deployed sources differ from local CPU baseline')
    targets = (unit,) if unit else UNITS
    if any((TASK / f'out/{mode}_{gate_name(u, source)}.json').exists() for u in targets):
        raise FileExistsError('refusing to overwrite prior gate evidence')

    def record(stage, **data):
        event = dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(), **data)
        with (job / 'dynamic.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(event, allow_nan=False) + '\n')
        print(f"STAGE {stage} {event['utc']} {data.get('unit', unit)}", flush=True)
        if stage == 'reference':
            case = pinned['cases'][unit]
            if any(data[key] != case[key] for key in ('sha256', 'inputs_sha256')):
                raise ValueError('CPU reference or inputs changed since G1')

    if mode == 'g1':
        record('cpu_tests_start')
        tests = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(HERE), '-p', 'test_*_ref.py', '-v']
        if unit:
            tests.extend(['-k', 'test_' + unit.removeprefix('MIG_').lower() + '_'])
        subprocess.run(tests, check=True)
        record('cpu_tests_finished')
        observed = baseline(record, targets)
        if observed['source'] != source:
            raise ValueError('source changed during G1')
        failed = []
        for u in targets:
            case = observed['cases'][u]
            passed = case == pinned['cases'][u]
            if not passed:
                failed.append(u)
            publish('g1', u, source, dict(status='PASS' if passed else 'FAIL', case=case))
        if failed:
            raise ValueError(f'server CPU and local diagnostic inputs/outputs differ: {failed}')
    else:
        from isolated import run
        prior = json.loads((TASK / f'out/g1_{name}.json').read_text())
        check_prior(prior, unit, pinned)
        cache = Path('/root/ksh/cache/t158') / job.name
        try:
            result = run(unit, str(ROOT), str(cache), str(job / 'compile_failures'), THREADS, record)
        except Exception as exc:
            publish('g2', unit, pinned['source'], dict(status='FAIL', error=f'{type(exc).__name__}: {exc}'))
            raise
        publish('g2', unit, pinned['source'], dict(status='PASS', evidence=result))
    record('finished')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='mode', required=True)
    sub.add_parser('baseline').add_argument('output', type=Path)
    sub.add_parser('g1').add_argument('unit', nargs='?', choices=UNITS)
    device = sub.add_parser('g2')
    device.add_argument('unit', choices=UNITS)
    device.add_argument('--isolated', action='store_true', required=True)
    device.add_argument('--record-compile-failures', action='store_true', required=True)
    args = ap.parse_args()
    if args.mode == 'baseline':
        data = baseline(lambda stage, **fields: print(stage, fields['unit'], flush=True))
        write_new(args.output, data)
    else:
        execute(args.mode, getattr(args, 'unit', None))


if __name__ == '__main__':
    main()
