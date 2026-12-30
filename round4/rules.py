"""Engineering promotion rule declared before the Lite-only pilot."""
import numpy as np
from round1.codec import check

TRIAL = 20261212
REPEAT = 20261213
RULE = {
    "single_equal": True, "single": 110, "side": 57, "hold": 195, "rise": 96, "seam": 589,
    "positive_lower_ci": ["90", "180"], "express_warn_lt": [56, 200],
    "passed_rise_warn_lt": [15, 96], "groups": 8, "draws": 10000, "bootstrap_seed": 904,
    "ci": [.025, .975], "updates": 2000, "further_total_per_seed": 10000,
    "training_seeds": [TRIAL, REPEAT],
}


def paired(a, b, groups, *, n_groups=8, per_group=None):
    """Resample intact sources including all correlated prefixes and noise seeds."""
    a, b, g = np.asarray(a, float), np.asarray(b, float), np.asarray(groups)
    check(a.ndim == 1 and a.shape == b.shape == g.shape and len(a) > 0
          and np.isfinite(a).all() and np.isfinite(b).all(), "invalid bootstrap inputs")
    labels = sorted(set(groups))
    check(len(labels) == n_groups, "wrong number of groups")
    counts = np.array([(g == k).sum() for k in labels], float)
    if per_group is not None:
        check((counts == per_group).all(), "unbalanced frozen design")
    deltas = np.array([(a-b)[g == k].sum() for k in labels])
    rng = np.random.default_rng(RULE["bootstrap_seed"])
    ids = rng.integers(n_groups, size=(RULE["draws"], n_groups))
    samples = deltas[ids].sum(1)/counts[ids].sum(1)
    low, high = np.quantile(samples, RULE["ci"])
    return dict(n=len(a), delta=float((a-b).mean()), lower=float(low), upper=float(high),
                clusters=n_groups, gains=int((a > b).sum()), losses=int((a < b).sum()))


def gate(scores, delta):
    checks = {k: scores[k] >= RULE[k] for k in ("side", "hold", "rise", "seam")}
    checks["single"] = bool(scores["single_equal"] and scores["single"] == RULE["single"])
    for n in RULE["positive_lower_ci"]:
        checks["gain_"+n] = delta[n]["lower"] > 0.
    for tag, size in (("express_warn", 200), ("passed_rise_warn", scores["rise"])):
        num, den = RULE[tag+"_lt"]
        checks[tag] = size > 0 and scores[tag]*den < num*size
    return dict(checks=checks, passed=all(checks.values()))
