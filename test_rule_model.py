"""MCMC vs exact enumeration on a tiny rule-list problem.

Exact: enumerate every rule list (m <= 2 rules, <= 2 predicates each, 2 features); a threshold only matters through
the interval (between consecutive data or query values) it falls in, so each predicate = (feature, direction, interval) with prior mass interval/range.
Run:  python test_rule_model.py [strong]
"""
import itertools
import numpy as np
from scipy.special import logsumexp
import rule_model as rm


def exact(model, X, y, Xq):
    preds = []
    for f in range(model.F):
        # break at data AND query values: likelihood and the queries' predictions are then constant per interval
        v = np.unique(np.concatenate([X[:, f], Xq[:, f]])); v = v[(v > model.lo[f]) & (v < model.hi[f])]
        e = np.concatenate([[model.lo[f]], v, [model.hi[f]]])
        for d in (0, 1):
            for k in range(len(e) - 1):
                if e[k + 1] > e[k]:
                    preds.append(((f, d, (e[k] + e[k + 1]) / 2), np.log((e[k + 1] - e[k]) / model.rng_len[f]) - np.log(2 * model.F)))
    rules = []
    for L in range(1, model.l_max + 1):
        for combo in itertools.product(preds, repeat=L):
            rules.append(([p for p, _ in combo], model.Pl[L] + sum(w for _, w in combo)))
    logw, P = [], []
    for m in range(model.m_max + 1):
        for lst in itertools.product(rules, repeat=m):
            rs = [r for r, _ in lst]
            logw.append(model.Pm[m] + sum(w for _, w in lst) + model.loglik(rs, X, y))
            P.append(model.predict(rs, X, y, Xq))
    logw = np.array(logw); w = np.exp(logw - logsumexp(logw))
    return np.einsum('h,hqo->qo', w, np.array(P)), len(logw)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    X = np.array([[0.1, 0.8], [0.4, 0.2], [0.6, 0.9], [0.9, 0.5]])
    y = np.array([0, 1, 1, 2])
    Xq = np.array([[0.2, 0.5], [0.5, 0.5], [0.8, 0.1], [0.95, 0.95]])
    import sys
    cfg = dict(lam=1.0, eta=1.0, m_min=0)
    if 'strong' in sys.argv:   # 2026-11-16 prior shape: empty list forbidden, long rules favoured
        cfg = dict(lam=6.0, eta=6.0, m_min=1)
    model = rm.RuleListModel(lo=[0, 0], hi=[1, 1], alpha=0.5, m_max=2, l_max=2, **cfg)
    print('prior', cfg)
    ref, n = exact(model, X, y, Xq)
    print(f'exact: {n} rule lists enumerated')
    est = []
    for c in range(8):
        _, S = model.run(X, y, 60000, np.random.default_rng(100 + c), thin=5, burn=5000)
        est.append(rm.predictive(model, S, X, y, Xq))
    est = np.array(est)
    err = np.abs(est.mean(0) - ref).max()
    se = est.std(0).max() / np.sqrt(len(est))
    print('exact P(outcome|query):\n', ref.round(4))
    print('MCMC  (mean of 8 chains):\n', est.mean(0).round(4))
    print(f'max |MCMC - exact| = {err:.4f}   (max chain-to-chain SE = {se:.4f})')
    assert err < max(0.01, 4 * se), 'MCMC disagrees with exact enumeration'
    print('OK')
