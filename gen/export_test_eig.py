"""EIG test case for the Gen port (2026-12-06): Python's run_rules_eig.eig (mode A) on the final 600 samples of the
Python EIG-A run, seed 0, for 300 held-out candidates. Julia's eig_a on the same samples must match.
Writes gen/data/test_eig.json.   Run from the project root:  python gen/export_test_eig.py
"""
import json, os, pickle, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import rule_model as rm, run_rules as rr, run_rules_eig as re_

d = pickle.load(open('data/rules_eig_A.pkl', 'rb')); r = d['runs'][0]
model = rm.RuleListModel(d['lo'], d['hi'], **rr.PRIOR)
H = rr.heldout(); Xc = np.array([h['x'] for h in H], float)
e, _ = re_.eig(model, r['final_samples'], r['X'], r['y'], Xc, 'A')
json.dump(dict(samples=[[[[int(f) + 1, int(dd), float(t)] for f, dd, t in rule] for rule in s] for s, _ in r['final_samples']],
               X=r['X'].tolist(), y=(np.asarray(r['y']) + 1).tolist(), Xc=Xc.tolist(), eig=e.tolist()),
          open('gen/data/test_eig.json', 'w'))
print('samples', len(r['final_samples']), 'candidates', len(Xc), 'EIG range', e.min().round(4), e.max().round(4))
