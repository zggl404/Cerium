#!/usr/bin/env python3
"""Profile native single-GPU B33 ResNet20 or replay a matching Nsight SQLite export."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

from analysis_b33.analyze import BOOT, MAIN, CATEGORIES, SAMPLES, profile, read_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODULES = (BOOT, 'relu', MAIN)


def markdown(report):
    rows = report['categories']
    if tuple(r['category'] for r in rows) != CATEGORIES:
        raise ValueError('Unexpected category order')
    if sum(r['calls'] for r in rows) != report['calls']:
        raise ValueError('Category counts do not match the graph')

    def line(cells):
        return '| ' + ' | '.join(cells) + ' |'

    return '\n'.join([
        line(['Model', *CATEGORIES, 'Kernel Sum']),
        line(['---'] + ['---:'] * (len(rows) + 1)),
        line(['**ResNet20 (ms)**', *(f"**{r['ms']:.3f}**" for r in rows),
              f"**{report['kernel_sum_ms']:.3f}**"]),
        line(['占比', *(f"{r['percent']:.2f}%" for r in rows), '100%']),
        line(['Kernel 调用次数', *(f"{r['calls']:,}" for r in rows), f"{report['calls']:,}"]),
    ]) + '\n'


def find_nsys():
    path = shutil.which(os.environ.get('NSYS', 'nsys'))
    if not path and 'NSYS' not in os.environ:
        for candidate in sorted(Path('/opt/nvidia').glob('*/**/target-linux-x64/nsys'), reverse=True):
            if os.access(candidate, os.X_OK):
                return str(candidate)
    if not path:
        raise RuntimeError('Nsight Systems not found. Set NSYS to the nsys executable.')
    return str(Path(path).resolve())


def capture(outputs, out):
    nsys = find_nsys()
    env = os.environ.copy()
    env['PYTHONPATH'] = f"{ROOT}/build/cerium/python:" + env.get('PYTHONPATH', '')
    env['LD_LIBRARY_PATH'] = f"{ROOT}/build/cerium/runtime:/usr/local/cuda/lib64:" + env.get('LD_LIBRARY_PATH', '')
    env['TRACE_COUNT'] = str(1 + len(SAMPLES))
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('OMP_NUM_THREADS', '2')
    # Keep freshly generated benchmark keys and plaintexts separate from existing runs.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        for module in MODULES:
            source = outputs / 'compiled' / module
            dest = Path(tmp) / module
            dest.mkdir()
            for f in source.iterdir():
                if f.name not in ('evalkeys', 'plaintexts'):
                    (dest / f.name).symlink_to(f)
        env['CERIUM_PROFILE_COMPILED'] = tmp
        cmd = [nsys, 'profile', '--sample=none', '--cpuctxsw=none', '--trace=cuda,nvtx',
               '--cuda-graph-trace=node', '--capture-range=cudaProfilerApi',
               '--capture-range-end=stop', '--export=sqlite', f'--output={out}/graph',
               sys.executable, '-u', 'analysis_b33/measure.py', 'trace', 'bundled',
               str(out / 'graph.jsonl')]
        log = out / 'profile.log'
        print(f'Profiling 1 warm-up and {len(SAMPLES)} measured images. Log: {log}', file=sys.stderr)
        with log.open('w') as stream:
            result = subprocess.run(cmd, cwd=HERE, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Nsight Systems exited with {result.returncode}. See {log}')
    read_rows(out / 'graph.jsonl', [0, *SAMPLES])
    return out / 'graph.sqlite'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sqlite', type=Path, help='Replay a graph.sqlite file without a GPU.')
    parser.add_argument('--outputs', type=Path, default=HERE / 'outputs',
                        help='Matching Cerium build outputs with generated CUDA and ll.functions.')
    parser.add_argument('--out-dir', type=Path, default=HERE / 'logs',
                        help='Parent of the unique run directory.')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without Python -O so trace consistency checks are enabled.')
    outputs = args.outputs.resolve()
    for module in MODULES:
        src = outputs / module / 'partition_0'
        if not (src / 'll.functions').is_file() or not any(src.glob('kernels_*.cu')):
            parser.error(f'Missing generated sources in {src}. Compile ResNet20 or specify --outputs.')
        if not args.sqlite and not (outputs / 'compiled' / module / 'function_map_0.so').is_file():
            parser.error(f'Missing compiled module {module}. Run benchmarks/resnet20/compile.sh first.')
    if not args.sqlite and not (HERE / 'resnet20_params.pkl').is_file():
        parser.error('Missing resnet20_params.pkl. Run benchmarks/resnet20/compile.sh first.')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='six-category-', dir=args.out_dir.resolve()))
    trace = args.sqlite or capture(outputs, out)
    db = sqlite3.connect(trace.resolve(strict=True).as_uri() + '?mode=ro', uri=True)
    try:
        report = profile(db, outputs, out)
    finally:
        db.close()
    table = markdown(report)
    (out / 'profile.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'table.md').write_text(table, encoding='utf-8')
    print(f'Results: {out}', file=sys.stderr)
    print(table, end='')


if __name__ == '__main__':
    main()
