"""UCB-property, random value (2026-12-07). No MIX coin. Pools as mode A. Property = argmax over properties of
max_{candidates of that property} [EIG_A + beta/sqrt(1+n_prop)] (the property pure UCB would pick); value = the first
candidate of that property in pool order that simulates to a non-'other' outcome; if none, next-highest property.
n_prop counts accepted interventions (demo excluded). Derived from run_ucb.py (which is a copy of run_rules_eig.run
mode A with the bonus):
  score(a) = EIG_A(a) + beta / sqrt(1 + n_prop(a))
  n_prop(a) = number of interventions run so far (steps 1..t-1, demo excluded) whose property == a's property.
Pools, rng consumption, sampler seeds, checkpoints and transfer are as mode A. Fallback: next candidate of the same
property in pool order, then the next property. (beta = 0 does NOT reproduce mode A: the value pick differs.)
    python explore/ucb/run_ucbprop_randval.py --beta 2 --out explore/ucb/rules_ucbprop_randval_b2.0.pkl     (run from project root)
"""
import argparse, copy, multiprocessing as mp, os, pickle, sys, time
from collections import Counter
sys.path.insert(0, os.getcwd())
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
import rule_model as rm, run_rules as rr, scene as sc, vt_catapult as vc
from run_rules_eig import eig, N_POOL


def run(seed, beta, lo, hi, H, E1, variants):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    model = rm.RuleListModel(lo, hi, **rr.PRIOR)
    smp = rr.Sampler(model, 1000 + seed)
    wd0 = sc.demo_world()
    o0 = rr.observe(wd0, sc.DEMO_ACTION)
    X, y = [sc.features(wd0, sc.DEMO_ACTION)], [rr.LAB[o0]]
    log = [dict(step=0, prop='demo', value=None, outcome=o0)]
    HX, Hy = np.array([h['x'] for h in H]), np.array([h['y'] for h in H])
    hist, n_fallback = [], 0
    n_prop = Counter()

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
        pool = []
        for _ in range(N_POOL):
            p, v, wd, a = sc.sample_intervention(rng, wd0)
            if sc.scene_valid(wd):
                pool.append((p, v, wd, a))
        Xc = np.array([sc.features(wd, a) for _, _, wd, a in pool])
        e, tot = eig(model, S, np.array(X), np.array(y), Xc, 'A')
        bonus = np.array([beta / np.sqrt(1 + n_prop[q]) for q, _, _, _ in pool])
        score = e + bonus
        # property score = best candidate score within the property (= the property pure UCB would pick first)
        props = {}
        for j, (q, _, _, _) in enumerate(pool):
            props.setdefault(q, []).append(j)            # candidate indices in pool order
        pscore = {q: score[js].max() for q, js in props.items()}
        porder = sorted(props, key=lambda q: -pscore[q])
        n_try, found = 0, False
        for prank, q in enumerate(porder):
            for i in props[q]:                             # value = first working candidate in pool order
                p, v, wd, a = pool[i]
                o = rr.observe(wd, a)
                if o is not None and o != 'other':
                    found = True; break
                n_try += 1
            if found:
                break
        assert found, 'no candidate in any property simulated to a non-other outcome'
        n_fallback += n_try; rank = n_try
        top_i = int(np.argmax(score))
        n_prop[p] += 1
        X.append(Xc[i]); y.append(rr.LAB[o])
        log.append(dict(step=t, how=f'UCBPROPRV{beta}', prop=p, value=v, outcome=o, eig=float(e[i]), bonus=float(bonus[i]),
                        score=float(score[i]), prop_score=float(pscore[p]), prop_rank=prank, n_cand_prop=len(props[p]),
                        top_prop=pool[top_i][0], top_value=pool[top_i][1], eig_top=float(e[top_i]), rank=rank, pool=len(pool), eig_pool_mean=float(e.mean()),
                        eig_pool_max=float(e.max()), H_total=float(tot[i])))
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
    print(f'seed {seed} beta {beta}: {time.time() - t0:.0f}s, fallbacks {n_fallback}, '
          f'held-out at 100 {hist[-1]["heldout"]:.3f}', flush=True)
    return dict(seed=seed, mode=f'UCBPROPRV{beta}', beta=beta, log=pd.DataFrame(log), n_fallback=n_fallback, hist=hist,
                transfer=pd.DataFrame(trans), X=Xa, y=ya, final_samples=S)


def _run(args):
    return run(*args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(range(8)))
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--n', type=int, default=rr.N_INTERVENTIONS)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rr.N_INTERVENTIONS = a.n
    rr.CHECKPOINTS = [c for c in rr.CHECKPOINTS if c <= a.n] + ([a.n] if a.n not in rr.CHECKPOINTS else [])
    base = pickle.load(open('data/rules_runs.pkl', 'rb'))
    lo, hi = base['lo'], base['hi']
    H = rr.heldout()
    E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv')
    variants = {lv: rr.grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
    print('beta', a.beta, 'prior', rr.PRIOR, 'pool', N_POOL, flush=True)
    with mp.get_context('fork').Pool(min(a.procs, len(a.seeds))) as pool:
        runs = pool.map(_run, [(s, a.beta, lo, hi, H, E1, variants) for s in a.seeds])
    pickle.dump(dict(runs=runs, lo=lo, hi=hi, features=sc.FEATURE_NAMES, n_heldout=len(H), prior=rr.PRIOR,
                     mode=f'UCBPROPRV{a.beta}', beta=a.beta, n_pool=N_POOL), open(a.out, 'wb'))
    print('wrote', a.out)
