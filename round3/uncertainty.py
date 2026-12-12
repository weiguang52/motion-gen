"""Supplementary paired intervals for the pre-specified ranking, conditional on one training run."""
from pathlib import Path
import json
import os

import numpy as np

from round1.codec import check


def compute(protocol, scores, stats):
    """Resample a source once for all three conditions. Daily actions form a separate block."""
    rng = np.random.default_rng(protocol['bootstrap']['seed'])
    n = protocol['bootstrap']['draws']
    models = protocol['models']
    records = protocol['rows']
    rank = protocol['ranking']
    paired = [r for r in records if r['prefix_id']]
    daily = [r for r in records if not r['prefix_id']]
    groups = sorted({r['group'] for r in paired})
    actions = sorted({r['action'] for r in daily})
    check(len(groups) == 8 and len(actions) == 16, 'unexpected cluster counts')
    trials = [('express', 'continuous_expression'), ('hold', 'continuous_still'),
              ('rise', 'continuous_rise')]

    def success(m, rows, key, size):
        check(len(rows) == size, 'unbalanced cells')
        return np.mean([scores[m][r['case_id']][key] for r in rows])

    def weighted(m, g):
        s = [r for r in paired if r['group'] == g]
        return sum(rank[k]*success(m, [r for r in s if r['condition'] == c],
                                   'continuous_success', 25) for c, k in trials)

    x = np.array([[weighted(m, g) for g in groups] for m in models])
    y = rank['single_segment']*np.array([[success(m, [r for r in daily if r['action'] == a],
                                                 'success', 10) for a in actions] for m in models])
    z = x.mean(1)+y.mean(1)
    check(np.allclose(z, [stats['ranking'][m] for m in models]), 'ranking disagreement')
    b = x[:, rng.integers(0, len(groups), (n, len(groups)))].mean(2)
    b += y[:, rng.integers(0, len(actions), (n, len(actions)))].mean(2)

    def ci(mean, series):
        return [float(mean), *np.quantile(series, [.025, .975]).tolist()]

    out = {m: ci(z[i], b[i]) for i, m in enumerate(models)}
    for name, a, d in [('v2_delta', 'v2_2k', 'v2_base'), ('hy_delta', 'hy_2k', 'hy_base'),
                       ('hy_minus_v2_2k', 'hy_2k', 'v2_2k')]:
        i, j = models.index(a), models.index(d)
        out[name] = ci(z[i]-z[j], b[i]-b[j])
    return out


def main():
    root = Path(os.environ['Q'])

    def read(name):
        return json.loads((root/name).read_text(encoding='utf-8'))

    out = compute(read('frozen_eval/protocol.json'), read('scores.json'), read('statistics.json'))
    data = json.dumps(out, allow_nan=False, indent=2)
    with (root/'rank_ci.json').open('x', encoding='utf-8') as f:
        f.write(data)
    print('SCORE_CI', out)


if __name__ == '__main__':
    main()
