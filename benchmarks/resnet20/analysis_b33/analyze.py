"""Join native CUDA source, graph IR, Nsight Systems and plaintext references."""
import csv
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

CATEGORIES = ('NTT', 'BConv', 'IP', 'Elem-Op', 'Fused', 'Other')
MAIN = 'main_1gpus'
BOOT = 'bootstrap_32K_33_1gpus'
SAMPLES = list(range(1, 6))


def classify(body):
    instr = re.findall(r'//\s*([a-z]+) (.*)', body.split('__host__')[0])
    ops = {op for op, _ in instr}
    sources = {v for op, line in instr if op in ('mup', 'mad', 'mul')
               for v in re.findall(r'\b([a-z])\d+\(', line.split(':')[-1])}
    if not ops or ops - set('mul mup mad rot con mov add sub mod rsv pmu'.split()):
        raise ValueError(ops)
    if 'k' in sources:
        category = 'Fused' if sources & {'p', 's'} else 'IP'
    elif ops & {'mul', 'mup', 'mad', 'pmu'}:
        category = 'Elem-Op'
    elif ops & {'rot', 'con', 'mov', 'mod', 'rsv'}:
        category = 'Other'
    else:
        category = 'Elem-Op'
    return category, '+'.join(sorted(ops)), ''.join(sorted(sources))


def inventory(root):
    labels, expected = {}, Counter()
    calls = Counter(re.findall(r'\.function_name: (\w+)', (root / MAIN / 'partition_0/ll.functions').read_text()))
    assert calls == {BOOT: 20, 'relu': 19}
    calls[MAIN] = 1
    for module, count in calls.items():
        path = root / module / 'partition_0'
        types = dict(re.findall(r'function(\d+) \{\s+.id: \d+\s+.type: (\w+)',
                                (path / 'll.functions').read_text()))
        for kind in types.values():
            if kind in ('ntt', 'int', 'sud'):
                for step in (0, 1):
                    name = (module, f'{kind}_{step}')
                    labels[name] = ('NTT', kind, '')
                    expected[name] += count
            elif kind == 'bco':
                labels[module, 'bco'] = ('BConv', kind, '')
                expected[module, 'bco'] += count
            elif kind not in ('generic', 'pmu', 'rsv', 'call', 'mov'):
                raise ValueError(kind)
        for f in path.glob('kernels_*.cu'):
            for body in f.read_text().split('__global__')[1:]:
                kernel = re.search(r'_kernel_(\w+)\(', body)[1]
                if kernel.startswith('bco'):
                    continue
                kind = types[kernel.split('_')[-1]]
                if kind == 'mov':
                    continue  # skipped by the runtime in CUDA Graph mode
                name = (module, kernel)
                assert name not in labels
                labels[name] = classify(body)
                expected[name] += count
        assert sum(val for (m, _), val in expected.items() if m == module) == count * sum(
            2 if t in ('int', 'ntt', 'sud') else 0 if t in ('mov', 'call') else 1
            for t in types.values())
    return labels, expected


def read_rows(path, ids):
    import numpy as np
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['image'] for r in rows] == list(ids)
    x = np.array([r['logits'] for r in rows])
    assert x.shape == (len(rows), 10) and np.isfinite(x).all()
    assert np.array_equal(x.argmax(axis=1), [r['pred'] for r in rows])
    return rows, x


def accuracy(raw, out):
    import numpy as np
    ref = np.load(raw / 'reference.npz')
    rows, x = read_rows(raw / 'accuracy.jsonl', range(100))
    trace, y = read_rows(raw / 'graph.jsonl', range(6))
    labels = ref['labels']
    pred = x.argmax(axis=1)
    assert np.array_equal(labels, [r['label'] for r in rows])
    assert np.array_equal(labels[:6], [r['label'] for r in trace])
    assert np.array_equal(y.argmax(axis=1), pred[:6])
    stats = dict(correct=int(sum(labels == pred)), first25_correct=int(sum(labels[:25] == pred[:25])),
                 errors=np.flatnonzero(labels != pred).tolist(),
                 profile_correct=int(sum(labels[1:6] == pred[1:6])),
                 profile_max_change=float(abs(x[:6]-y).max()))
    ms = np.array([r['ms'] for r in rows])
    for ids in (SAMPLES, list(range(1, 100))):
        v = ms[ids]
        stats[f'latency_ms_1_to_{ids[-1]}'] = dict(mean=v.mean(), median=np.median(v),
                                                    min=v.min(), max=v.max())
    results = [dict(image=r['image'], label=r['label'], fhe=r['pred'], ms=r['ms']) for r in rows]
    for key in ('poly', 'relu'):
        z = ref[key]
        diff = x - z
        p = z.argmax(axis=1)
        stats[key] = dict(correct=int(sum(labels == p)), agree=int(sum(pred == p)),
                          rmse=np.sqrt(np.mean(diff**2)), mae=abs(diff).mean(),
                          max_abs=abs(diff).max(), max_at=list(map(int, np.unravel_index(abs(diff).argmax(), diff.shape))))
        for i, r in enumerate(results):
            r[key] = int(p[i])
            r[key+'_max_abs'] = abs(diff[i]).max()
    save(out / 'accuracy.csv', results)
    np.savez_compressed(out / 'logits.npz', labels=labels, fhe=x, poly=ref['poly'], relu=ref['relu'], trace=y)
    return stats


def save(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def profile(db, root, out):
    labels, expected = inventory(root)
    ranges = {int(name.split('-')[-1]): (start, end) for name, start, end in db.execute(
        "SELECT text,start,end FROM NVTX_EVENTS WHERE text LIKE 'b33-image-%'")}
    assert sorted(ranges) == SAMPLES
    query = """
    SELECT k.start, k.end, k.graphNodeId, k.correlationId, s.value
    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName=s.id
    WHERE k.start>=? AND k.end<=? ORDER BY k.start
    """
    launches = {corr: (a, b) for corr, a, b in db.execute("""
        SELECT r.correlationId,r.start,r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaGraphLaunch%'""")}
    total, per_image, by_stage, by_kernel = Counter(), [], Counter(), Counter()
    nodes = {}
    assert len(launches) == len(SAMPLES)
    for i in SAMPLES:
        left, right = ranges[i]
        hits, ns, seen, ids = Counter(), Counter(), {}, set()
        duration = 0
        for a, b, node, corr, name in db.execute(query, (left, right)):
            m = re.search(r'Cerium::(\w+)::_kernel_(\w+)[(<]', name)
            if m is None:
                raise ValueError(name)
            key = m.groups()
            category = labels[key][0]
            assert node and node not in seen and b >= a
            seen[node] = key
            ids.add(corr)
            hits[key] += 1
            duration += b-a
            ns[category] += b-a
            by_stage[key[0], category] += b-a
            by_kernel[key] += b-a
        assert hits == expected, (hits-expected, expected-hits)
        assert not nodes or nodes == seen
        nodes = seen
        assert len(ids) == 1
        start, end = launches.pop(ids.pop())
        assert left <= start <= end <= right
        assert sum(ns.values()) == duration
        total.update(ns)
        per_image.append(dict(image=i, **{c: ns[c]/1e6 for c in CATEGORIES},
                              kernel_sum_ms=duration/1e6, nvtx_ms=(right-left)/1e6))
    assert not launches
    count, duration = db.execute('SELECT count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchone()
    assert count == len(SAMPLES)*len(nodes)
    assert duration == sum(total.values()) == sum(by_kernel.values()) == sum(by_stage.values())
    scale = 1e6*len(SAMPLES)
    calls = Counter()
    for key, n in expected.items():
        calls[labels[key][0]] += n
    timing = [dict(category=c, calls=calls[c], ms=total[c]/scale, percent=100*total[c]/duration)
              for c in CATEGORIES]
    stages = []
    for m, n in [(MAIN, 1), (BOOT, 20), ('relu', 19)]:
        times = {c: by_stage[m,c]/scale for c in CATEGORIES}
        stages.append(dict(module=m, calls=n, **times, total_ms=sum(times.values()),
                           per_call_ms=sum(times.values())/n))
    save(out / 'stages.csv', stages)
    save(out / 'timing.csv', timing)
    save(out / 'samples.csv', per_image)
    save(out / 'kernels.csv', [
        dict(module=k[0], kernel='_kernel_'+k[1], category=labels[k][0],
             ops=labels[k][1], mul_sources=labels[k][2], calls=expected[k],
             ms=t/scale, percent=100*t/duration)
        for k, t in by_kernel.most_common()])
    return dict(samples=SAMPLES, calls=len(nodes), total_calls=count, sum_ns=duration,
                kernel_sum_ms=duration/scale, categories=timing, modules=stages)


if __name__ == '__main__':
    raw, root, out = map(Path, sys.argv[1:4])
    out.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect((raw / 'graph.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
    summary = dict(accuracy=accuracy(raw, out), profile=profile(db, root, out))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
