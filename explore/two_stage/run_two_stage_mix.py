"""2s-argmin + MIX (2026-12-07): each step the MIX coin (rng_c = default_rng(20000+seed); 'EIG' if rng_c.random() < 0.5
else 'random'). EIG steps: 2s-argmin (below). Random steps: 200-candidate pool over all properties (invalid dropped), first
candidate in pool order with a non-'other' outcome (MIX random rule). Both pools from rng = default_rng(seed) in step order;
n_prop counts every accepted intervention (random steps included, demo excluded). Copied from run_two_stage.py.
    python explore/two_stage/run_two_stage_mix.py --out explore/two_stage/rules_2s_argmin_mix.pkl
Original docstring of run_two_stage.py:
Two-stage intervention choice (2026-12-07): stage 1 picks the property without the posterior, stage 2 draws a
200-candidate pool from that property only and takes the highest-EIG-A candidate (fallback as mode A: invalid scenes
dropped from the pool; if the chosen one simulates to None/'other', take the next highest).
Stage-1 variants:
  argmin : least-tested property so far (ties at random, rng_p = default_rng(30000 + seed))
  inv    : property sampled with prob proportional to 1/(1 + n_prop)  (rng_p)
  unif   : uniformly random property                                   (rng_p)
n_prop counts executed (accepted) interventions per property; the demo is not counted.
Everything else (sampler seed 1000+seed, demo, checkpoints, transfer, pool rng default_rng(seed)) as run_rules_eig.run.
    python explore/two_stage/run_two_stage.py --stage1 argmin --out explore/two_stage/rules_2s_argmin.pkl
"""
import argparse, copy, multiprocessing as mp, os, pickle, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import rule_model as rm, run_rules as rr, scene as sc, vt_catapult as vc
from run_rules_eig import eig, N_POOL


def pick_prop(stage1, counts, rng_p):
    n = np.array([counts[p] for p in sc.PROPS], float)
    if stage1 == 'argmin':
        cand = np.flatnonzero(n == n.min()); return sc.PROPS[rng_p.choice(cand)]
    if stage1 == 'inv':
        w = 1 / (1 + n); return sc.PROPS[rng_p.choice(len(n), p=w / w.sum())]
    if stage1 == 'unif':
        return sc.PROPS[rng_p.integers(len(n))]
    raise ValueError(stage1)


def run(seed, stage1, lo, hi, H, E1, variants):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    rng_p = np.random.default_rng(30_000 + seed)
    model = rm.RuleListModel(lo, hi, **rr.PRIOR)
    smp = rr.Sampler(model, 1000 + seed)
    wd0 = sc.demo_world()
    o0 = rr.observe(wd0, sc.DEMO_ACTION)
    X, y = [sc.features(wd0, sc.DEMO_ACTION)], [rr.LAB[o0]]
    log = [dict(step=0, prop='demo', value=None, outcome=o0)]
    HX, Hy = np.array([h['x'] for h in H]), np.array([h['y'] for h in H])
    hist, n_fallback, n_repool = [], 0, 0
    counts = {p: 0 for p in sc.PROPS}
    rng_c = np.random.default_rng(20_000 + seed)   # MIX coin, as run_rules_eig

    def checkpoint(step):
        Xa, ya = np.array(X), np.array(y)
        S = smp.advance(Xa, ya, rr.ITER_EVAL, keep=True)
        hist.append(dict(step=step,
                         heldout=rr.p_true(rm.predictive(model, S, Xa, ya, HX), Hy),
                         original_grid=rr.p_true(rm.predictive(model, S, Xa, ya, E1[0]), E1[1]),
                         usage=rr.feature_usage(S, sc.F),
                         n_rules=float(np.mean([len(r) for r, _ in S])),
                         size=rr.active_counts(model, S, Xa),
                         rules=rr.summarize_rules(model, S)))
        return S

    S = checkpoint(0)
    for t in range(1, rr.N_INTERVENTIONS + 1):
        how = 'EIG' if rng_c.random() < 0.5 else 'random'
        prop = pick_prop(stage1, counts, rng_p) if how == 'EIG' else None
        found = False
        while not found:       # a fresh pool of the same property if every candidate fails (never expected)
            pool = []
            for _ in range(N_POOL):
                p, v, wd, a = sc.sample_intervention(rng, wd0, prop=prop)
                if sc.scene_valid(wd):
                    pool.append((p, v, wd, a))
            if not pool:
                n_repool += 1; continue
            Xc = np.array([sc.features(wd, a) for _, _, wd, a in pool])
            e, tot = eig(model, S, np.array(X), np.array(y), Xc, 'A')
            order = np.argsort(-e) if how == 'EIG' else np.arange(len(pool))
            for rank, i in enumerate(order):
                p, v, wd, a = pool[i]
                o = rr.observe(wd, a)
                if o is not None and o != 'other':
                    found = True; break
                if how == 'EIG': n_fallback += 1
            if not found: n_repool += 1
        counts[p] += 1
        X.append(Xc[i]); y.append(rr.LAB[o])
        log.append(dict(step=t, how=how, prop=p, value=v, outcome=o, eig=float(e[i]), rank=rank, pool=len(pool),
                        eig_pool_mean=float(e.mean()), eig_pool_max=float(e.max()), H_total=float(tot[i])))
        if t in rr.CHECKPOINTS:
            S = checkpoint(t)
        else:
            S = smp.advance(np.array(X), np.array(y), rr.ITER_PER_STEP, keep=True)

    Xa, ya = np.array(X), np.array(y)
    final_states = copy.deepcopy(smp.states)
    trans = []
    for lv, (VX, Vy, Vxy) in variants.items():
        zero = rm.predictive(model, S, Xa, ya, VX)
        rec = dict(level=lv, n=len(Vy), zero_shot=rr.p_true(zero, Vy), uniform=1 / 3)
        ones = []
        for k in rng.choice(len(Vy), size=min(rr.N_TRANSFER_OBS, len(Vy)), replace=False):
            smp.states = copy.deepcopy(final_states)
            X1, y1 = np.vstack([Xa, VX[k]]), np.append(ya, Vy[k])
            S1 = smp.advance(X1, y1, rr.ITER_EVAL, keep=True)
            ones.append(dict(xy=tuple(Vxy[k]), outcome=rr.OUT[Vy[k]], p_true=rr.p_true(rm.predictive(model, S1, X1, y1, VX), Vy)))
        rec['one_obs'] = float(np.mean([o['p_true'] for o in ones])); rec['one_obs_detail'] = ones
        trans.append(rec)
    print(f'seed {seed} 2s-{stage1}+MIX: {time.time() - t0:.0f}s, fallbacks {n_fallback}, repools {n_repool}, '
          f'held-out at 100 {hist[-1]["heldout"]:.3f}', flush=True)
    return dict(seed=seed, mode=f'2s-{stage1}+MIX', log=pd.DataFrame(log), n_fallback=n_fallback, n_repool=n_repool,
                hist=hist, transfer=pd.DataFrame(trans), X=Xa, y=ya, final_samples=S)


def _run(args):
    return run(*args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage1', choices=['argmin'], default='argmin')
    ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--n', type=int, default=rr.N_INTERVENTIONS)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rr.N_INTERVENTIONS = a.n
    rr.CHECKPOINTS = [c for c in rr.CHECKPOINTS if c <= a.n] + ([a.n] if a.n not in rr.CHECKPOINTS else [])
    base = pickle.load(open('data/rules_runs.pkl', 'rb'))
    assert base.get('prior', dict(lam=2.0, eta=1.0, m_max=6, l_max=3, m_min=0)) == rr.PRIOR, rr.PRIOR
    lo, hi = base['lo'], base['hi']
    H = rr.heldout()
    E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv')
    variants = {lv: rr.grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
    print('stage1', a.stage1, 'prior', rr.PRIOR, 'pool', N_POOL, flush=True)
    with mp.get_context('fork').Pool(min(a.procs, a.seeds)) as pool:
        runs = pool.map(_run, [(s, a.stage1, lo, hi, H, E1, variants) for s in range(a.seeds)])
    pickle.dump(dict(runs=runs, lo=lo, hi=hi, features=sc.FEATURE_NAMES, n_heldout=len(H), prior=rr.PRIOR,
                     mode=f'2s-{a.stage1}+MIX', n_pool=N_POOL), open(a.out, 'wb'))
    print('wrote', a.out)
