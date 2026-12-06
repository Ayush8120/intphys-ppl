"""Rule-list experiment: demo + 100 random single-property interventions on Original, MCMC after each,
then zero-shot and one-observation transfer to the 10 Catapult variants.

    python run_rules.py --seeds 8            # writes data/rules_runs.pkl
"""
import argparse
import copy
import multiprocessing as mp
import os
import pickle
import time

os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd

import rule_model as rm
import scene as sc
import vt_catapult as vc

OUT = ['stationary', 'catapult', 'rolling']
LAB = {o: i for i, o in enumerate(OUT)}
N_INTERVENTIONS = 100
N_CHAINS = 4
ITER_PER_STEP = 600           # warm-started MH iterations per chain after each new observation
ITER_EVAL = 1500              # iterations per chain at an evaluation checkpoint (thin 10 -> 600 samples)
CHECKPOINTS = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
N_TRANSFER_OBS = 3            # one-observation updates per variant (each its own single observation)
HELDOUT_PATH = 'data/heldout_interventions.pkl'
PRIOR = dict(lam=2.0, eta=1.0, m_max=6, l_max=3, m_min=0)   # overridden by CLI flags


# --------------------------------------------------------------------------- shared inputs
def feature_ranges(n=20000, seed=999):
    """Prior range of each feature = its span under the intervention distribution (no simulation), +5% margin."""
    rng = np.random.default_rng(seed)
    wd0 = sc.demo_world()
    X = np.array([sc.features(wd, a) for _, _, wd, a in (sc.sample_intervention(rng, wd0) for _ in range(n))])
    X = np.vstack([X, sc.features(wd0, sc.DEMO_ACTION)])
    lo, hi = X.min(0), X.max(0)
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def observe(wd, a):
    if not sc.scene_valid(wd):
        return None
    tr = vc.simulate(a, wd=wd)
    if tr is None:
        return None
    return vc.parse(tr, wd=wd)[0]


def heldout(n=300, seed=12345):
    """Held-out random single-property interventions with simulated outcomes (shared by all seeds)."""
    if os.path.exists(HELDOUT_PATH):
        return pickle.load(open(HELDOUT_PATH, 'rb'))
    rng = np.random.default_rng(seed)
    wd0 = sc.demo_world()
    rows = []
    while len(rows) < n:
        p, v, wd, a = sc.sample_intervention(rng, wd0)
        o = observe(wd, a)
        if o is None or o == 'other':
            continue
        rows.append(dict(prop=p, value=v, x=sc.features(wd, a), y=LAB[o]))
    pickle.dump(rows, open(HELDOUT_PATH, 'wb'))
    return rows


def grid_set(level, path):
    """Grid actions of a level (blue, 'other' removed) as (features, labels, xy)."""
    df = pd.read_csv(path)
    df = df[(df.color == 'blue') & (df.outcome != 'other')]
    if 'level' in df:
        df = df[df.level == level]
    wd = vc._world_dict(level)
    X = np.array([sc.features(wd, dict(x=r.x, y=r.y)) for r in df.itertuples()])
    return X, df.outcome.map(LAB).values, df[['x', 'y']].values


def p_true(P, y):
    return float(P[np.arange(len(y)), y].mean())


# --------------------------------------------------------------------------- one run
class Sampler:
    def __init__(self, model, seed):
        self.model, self.rng = model, np.random.default_rng(seed)
        # empty list if allowed; otherwise one 1-condition rule drawn from the prior (empty list has zero prior)
        self.states = [[] if model.m_min == 0 else [[model._new_pred(self.rng)]] for _ in range(N_CHAINS)]

    def advance(self, X, y, n_iter, keep=False):
        samples = []
        for c in range(N_CHAINS):
            self.states[c], S = self.model.run(X, y, n_iter, self.rng, init=self.states[c], thin=10)
            if keep:
                samples += S
        return samples


def summarize_rules(model, samples, top=3):
    """Most frequent rule-list structures, each with 5-95% threshold intervals and outcome probabilities."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r, lj in samples:
        groups[rm.structure_key(r)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:top]:
        T = np.array([[t for rule in r for _, _, t in rule] for r in rs]) if key and any(key) else np.zeros((len(rs), 0))
        out.append(dict(freq=len(rs) / len(samples), key=key, t_lo=np.percentile(T, 5, axis=0) if T.size else [],
                        t_med=np.median(T, axis=0) if T.size else [], t_hi=np.percentile(T, 95, axis=0) if T.size else [],
                        example=rs[len(rs) // 2]))
    return out


def active_counts(model, samples, X):
    """Per sample: rules covering >= 1 training experiment, and conditions whose removal changes which rule
    >= 1 training experiment is assigned to (a condition can be vacuous: its cutoff lies beyond all data)."""
    out = []
    for r, _ in samples:
        idx = model.assign(r, X)
        n_cov = int(sum((idx == i).any() for i in range(len(r))))
        n_act = 0
        for i, rule in enumerate(r):
            for j in range(len(rule)):
                r2 = [list(q) for q in r]; r2[i].pop(j)
                if len(r2[i]) == 0:          # dropping a rule's only condition -> rule fires always: compare that
                    r2[i] = []
                n_act += int((model.assign(r2, X) != idx).any())
        out.append((len(r), sum(len(q) for q in r), n_cov, n_act))
    a = np.array(out, float)
    return dict(n_rules=a[:, 0].mean(), n_conds=a[:, 1].mean(), n_rules_covering=a[:, 2].mean(), n_conds_active=a[:, 3].mean())


def feature_usage(samples, F):
    """P(feature f is tested by some rule) under the posterior."""
    u = np.zeros(F)
    for r, _ in samples:
        for f in {p[0] for rule in r for p in rule}:
            u[f] += 1
    return u / len(samples)


def run(seed, lo, hi, H, E1, variants):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    model = rm.RuleListModel(lo, hi, **PRIOR)
    smp = Sampler(model, 1000 + seed)
    wd0 = sc.demo_world()
    o0 = observe(wd0, sc.DEMO_ACTION)
    X, y = [sc.features(wd0, sc.DEMO_ACTION)], [LAB[o0]]
    log = [dict(step=0, prop='demo', value=None, outcome=o0)]
    excluded, n_invalid = [], 0
    HX, Hy = np.array([h['x'] for h in H]), np.array([h['y'] for h in H])
    hist = []

    def checkpoint(step):
        Xa, ya = np.array(X), np.array(y)
        S = smp.advance(Xa, ya, ITER_EVAL, keep=True)
        rec = dict(step=step,
                   heldout=p_true(rm.predictive(model, S, Xa, ya, HX), Hy),
                   original_grid=p_true(rm.predictive(model, S, Xa, ya, E1[0]), E1[1]),
                   usage=feature_usage(S, sc.F),
                   n_rules=float(np.mean([len(r) for r, _ in S])),
                   size=active_counts(model, S, Xa),
                   rules=summarize_rules(model, S))
        hist.append(rec)
        return S

    S = checkpoint(0)
    for t in range(1, N_INTERVENTIONS + 1):
        while True:
            p, v, wd, a = sc.sample_intervention(rng, wd0)
            o = observe(wd, a)
            if o is None:
                n_invalid += 1; continue
            if o == 'other':
                excluded.append(dict(step=t, prop=p, value=v)); continue
            break
        X.append(sc.features(wd, a)); y.append(LAB[o])
        log.append(dict(step=t, prop=p, value=v, outcome=o))
        if t in CHECKPOINTS:
            S = checkpoint(t)
        else:
            smp.advance(np.array(X), np.array(y), ITER_PER_STEP)

    # ---- transfer
    Xa, ya = np.array(X), np.array(y)
    final_states = copy.deepcopy(smp.states)
    trans = []
    for lv, (VX, Vy, Vxy) in variants.items():
        zero = rm.predictive(model, S, Xa, ya, VX)
        rec = dict(level=lv, n=len(Vy), zero_shot=p_true(zero, Vy), uniform=1 / 3)
        ones = []
        for k in rng.choice(len(Vy), size=min(N_TRANSFER_OBS, len(Vy)), replace=False):
            smp.states = copy.deepcopy(final_states)
            X1, y1 = np.vstack([Xa, VX[k]]), np.append(ya, Vy[k])
            S1 = smp.advance(X1, y1, ITER_EVAL, keep=True)
            ones.append(dict(xy=tuple(Vxy[k]), outcome=OUT[Vy[k]], p_true=p_true(rm.predictive(model, S1, X1, y1, VX), Vy)))
        rec['one_obs'] = float(np.mean([o['p_true'] for o in ones]))
        rec['one_obs_detail'] = ones
        trans.append(rec)
    smp.states = final_states
    print(f'seed {seed}: {time.time() - t0:.0f}s, invalid redraws {n_invalid}, excluded {len(excluded)}', flush=True)
    return dict(seed=seed, log=pd.DataFrame(log), excluded=pd.DataFrame(excluded), n_invalid=n_invalid,
                hist=hist, transfer=pd.DataFrame(trans), X=Xa, y=ya, final_samples=S)


def _run(args):
    return run(*args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--out', default='data/rules_runs.pkl')
    ap.add_argument('--n', type=int, default=N_INTERVENTIONS)
    for k, v in PRIOR.items():
        ap.add_argument('--' + k.replace('_', '-'), type=type(v), default=v)
    a = ap.parse_args()
    PRIOR = {k: getattr(a, k) for k in PRIOR}
    print('prior', PRIOR, flush=True)
    N_INTERVENTIONS = a.n
    CHECKPOINTS = [c for c in CHECKPOINTS if c <= a.n] + ([a.n] if a.n not in CHECKPOINTS else [])
    lo, hi = feature_ranges()
    H = heldout()
    E1 = grid_set('Original', 'data/gt_catapult_det.csv')
    variants = {lv: grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
    with mp.get_context('fork').Pool(a.seeds) as pool:
        runs = pool.map(_run, [(s, lo, hi, H, E1, variants) for s in range(a.seeds)])
    pickle.dump(dict(runs=runs, lo=lo, hi=hi, features=sc.FEATURE_NAMES, n_heldout=len(H), prior=PRIOR), open(a.out, 'wb'))
    print('wrote', a.out)
