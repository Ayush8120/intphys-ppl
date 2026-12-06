"""Test cases for the Gen port (2026-12-06): random hypotheses scored by the PYTHON model.
For each case: a rule list drawn from the Python prior (m, lengths, predicates), a data size N (prefix of seed-0
data), and Python's log_prior + loglik. Gen's trace score for the same choices must match.
Writes gen/data/test_hyps.json.   Run from the project root:  python gen/export_test_hyps.py
"""
import json, os, pickle, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import rule_model as rm, run_rules as rr

base = pickle.load(open('data/rules_runs.pkl', 'rb'))
model = rm.RuleListModel(base['lo'], base['hi'], **rr.PRIOR)
X, y = base['runs'][0]['X'], base['runs'][0]['y']
rng = np.random.default_rng(7)
cases = []
for c in range(500):
    m = int(rng.integers(0, model.m_max + 1))
    rules = [[model._new_pred(rng) for _ in range(int(rng.integers(1, model.l_max + 1)))] for _ in range(m)]
    if c % 5 == 0 and m:          # some cutoffs placed exactly between data values so rules really split the data
        f, d, _ = rules[0][0]; v = np.sort(np.unique(X[:, f]))
        if len(v) > 1:
            k = int(rng.integers(len(v) - 1)); rules[0][0] = (f, d, float((v[k] + v[k + 1]) / 2))
    N = int(rng.choice([0, 1, 10, 50, 101]))
    lp, ll = model.log_prior(rules), model.loglik(rules, X[:N], y[:N])
    cases.append(dict(rules=[[[int(f) + 1, int(d), float(t)] for f, d, t in r] for r in rules], N=N,
                      log_prior=float(lp), loglik=float(ll)))
json.dump(cases, open('gen/data/test_hyps.json', 'w'))
print('wrote', len(cases), 'cases; example', cases[3])
