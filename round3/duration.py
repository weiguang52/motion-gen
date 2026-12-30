"""Post hoc check for duration sensitivity. Separate output; never changes the official ranking."""
from collections import defaultdict
import sys
import time

import numpy as np
import torch

from round1.codec import check, decode201, decode272
from .metrics import measure


def merge(rows, original, swapped):
    """Each case contributes once to each duration. Keep its prefix, source, text and seed."""
    values = defaultdict(dict)
    cells = defaultdict(list)
    for r in rows:
        ident = r['case_id']
        group = r['condition']
        n = r['future_frames']
        check(n in (90, 180) and r['prefix_id'], 'expected a continuation')
        for duration, sample in [(n, original[ident]), (270-n, swapped[ident])]:
            check(ident not in values[duration], 'duplicate duration')
            values[duration][ident] = sample['continuous_success']
            cells[(group, duration)].append(sample)
    result = {}
    for group in ('express', 'hold', 'rise'):
        keys = [r['case_id'] for r in rows if r['condition'] == group]
        check(len(keys) == 200, 'wrong group size')
        result[group] = d = {}
        metrics = ['continuous_success', 'success', 'seam_ok', 'floor', 'high_tail']
        if group == 'express':
            metrics.append('action_ok')
        for n in (90, 180):
            d[str(n)] = {k: sum(int(x[k]) for x in cells[group, n]) for k in metrics}
        for i, j in ((90, 180), (180, 90)):
            d['only_'+str(i)] = sum(int(values[i][k] and not values[j][k]) for k in keys)
        d['both'] = sum(int(values[90][k] and values[180][k]) for k in keys)
    return result


@torch.no_grad()
def run(arm):
    from .protocol import ROOT, plan, load_json, bins
    from .secondary import write
    from .sample import Runner, validate_frozen

    check(arm in ('v2', 'hy') and torch.cuda.device_count() == 1, 'offline backend required')
    torch.manual_seed(20261212)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows, past = plan()
    digest = validate_frozen(rows)
    targets = [r for r in rows if r['prefix_id']]
    other = [dict(r, future_frames=270-r['future_frames']) for r in targets]
    original = load_json(ROOT/'scores.json')[arm+'_2k']
    runner = Runner(arm, rows)
    check(load_json(ROOT/'training_audit.json')['delta'][arm] == runner.delta, 'wrong adapter')
    out = {}
    started = time.monotonic()
    for i, (h, n, rr) in enumerate(bins(other, 10)):
        moves = runner.draw(rr, past, h, n, True).cpu().numpy()
        for r, x in zip(rr, moves):
            obs = past[r['prefix_id']]
            check(len(x) == n+h and np.array_equal(x[:h], obs[arm]), 'changed history')
            rest = obs['rest_joints']
            c = decode201(x, rest) if arm == 'hy' else decode272(x, rest, obs)
            out[r['case_id']] = measure(c, r)
        if i % 10 == 0:
            print('duration', arm, len(out), round(time.monotonic()-started, 1), flush=True)
    runner.ad.remove()
    check(len(out) == 600, 'missing supplemental cases')
    counts = merge(targets, original, out)
    write(ROOT/f'duration_{arm}.json', dict(protocol=digest, checkpoint=runner.delta,
          exploratory=True, swapped=out, counts=counts))
    print('DURATION_OK', arm, counts, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
