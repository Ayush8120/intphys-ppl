"""Rule-list experiment with EIG-chosen interventions (2026-11-22). Same as run_rules.py (demo + 100 interventions on
Original, MCMC after each, same checkpoints, held-out set, grid and transfer evaluation, same prior) except how each
intervention is chosen:
  pool   : 200 draws from the same random single-property intervention distribution (scene.sample_intervention);
           draws whose scene is invalid are dropped (no simulation needed to score a candidate)
  score  : EIG over the current posterior samples (equal weight each):
             A : H(mean_h p_h(a)) - mean_h H(p_h(a))           information about which rule list is true
             B : H(mean_h p_h(a)) - mean_h E[H(theta)]         ... plus each bucket's outcome frequencies theta,
                 theta ~ Dirichlet(counts + 0.5); E[H] exact: psi(A+1) - sum_k a_k/A psi(a_k+1)
           p_h(a) = (count + 0.5)/(bucket size + 1.5) of the bucket that h puts a in
  samples: the per-step sampler run (600 MH iterations per chain, every 10th kept -> 240 hypotheses); at checkpoints
           the 600 evaluation samples
  run    : simulate the highest-EIG candidate; if it is invalid or its outcome is 'other', take the next highest
Added 2026-11-22 (user choices):
  MIX       : each step a coin flip (p = 0.5): EIG-A, or random (first pool candidate that simulates to a non-'other'
              outcome = a random draw with redraws, as the baseline)
Baseline: data/rules_runs.pkl (random interventions, same prior and seeds).
    python run_rules_eig.py --mode A --out data/rules_eig_A.pkl
"""
import argparse, copy, multiprocessing as mp, os, pickle, time
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import pandas as pd
from scipy.special import digamma
import rule_model as rm, run_rules as rr, scene as sc, vt_catapult as vc

N_POOL = 200


def entropy(P):
    return -(P * np.log(np.clip(P, 1e-300, None))).sum(-1)


def eig(model, S, X, y, Xc, mode):
    """EIG of each candidate (rows of Xc) under the equally weighted hypotheses S. Returns (EIG, total H)."""
    n = len(Xc); mix = np.zeros((n, 3)); within = np.zeros(n)
    for r, _ in S:
        a = model.counts(r, X, y) + model.dc.a                    # (buckets, 3) Dirichlet parameters
        p = a / a.sum(1, keepdims=True); idx = model.assign(r, Xc)
        mix += p[idx]
        if mode == 'A':
            within += entropy(p)[idx]
        else:
            A = a.sum(1); within += (digamma(A + 1) - (a / A[:, None] * digamma(a + 1)).sum(1))[idx]
    mix /= len(S); within /= len(S); tot = entropy(mix)
    return tot - within, tot


def run(seed, mode, lo, hi, H, E1, variants):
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
    rng_c = np.random.default_rng(20_000 + seed)   # MIX coin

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
        how = mode
        if mode in ('A', 'B'):
            e, tot = eig(model, S, np.array(X), np.array(y), Xc, mode); order = np.argsort(-e)
        elif mode == 'MIX':
            e, tot = eig(model, S, np.array(X), np.array(y), Xc, 'A')
            how = 'EIG-A' if rng_c.random() < 0.5 else 'random'
            order = np.argsort(-e) if how == 'EIG-A' else np.arange(len(pool))
        for rank, i in enumerate(order):
            p, v, wd, a = pool[i]
            o = rr.observe(wd, a)
            if o is not None and o != 'other':
                break
            if how != 'random': n_fallback += 1
        X.append(Xc[i]); y.append(rr.LAB[o])
        log.append(dict(step=t, how=how, prop=p, value=v, outcome=o, eig=float(e[i]), rank=rank, pool=len(pool),
                        eig_pool_mean=float(e.mean()), eig_pool_max=float(e.max()), H_total=float(tot[i])))
        if t in rr.CHECKPOINTS:
            S = checkpoint(t)
        else:
            S = smp.advance(np.array(X), np.array(y), rr.ITER_PER_STEP, keep=True)

    # ---- transfer (as run_rules.run)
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
    print(f'seed {seed} mode {mode}: {time.time() - t0:.0f}s, fallbacks {n_fallback}, '
          f'held-out at 100 {hist[-1]["heldout"]:.3f}', flush=True)
    return dict(seed=seed, mode=mode, log=pd.DataFrame(log), n_fallback=n_fallback, hist=hist,
                transfer=pd.DataFrame(trans), X=Xa, y=ya, final_samples=S)


def _run(args):
    return run(*args)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['A', 'B', 'MIX'], required=True)
    ap.add_argument('--seeds', type=int, default=8); ap.add_argument('--n', type=int, default=rr.N_INTERVENTIONS)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rr.N_INTERVENTIONS = a.n
    rr.CHECKPOINTS = [c for c in rr.CHECKPOINTS if c <= a.n] + ([a.n] if a.n not in rr.CHECKPOINTS else [])
    base = pickle.load(open('data/rules_runs.pkl', 'rb'))
    # same prior as the random baseline (its pickle predates saving 'prior'; it used the model defaults = rr.PRIOR)
    assert base.get('prior', dict(lam=2.0, eta=1.0, m_max=6, l_max=3, m_min=0)) == rr.PRIOR, rr.PRIOR
    lo, hi = base['lo'], base['hi']
    H = rr.heldout()
    E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv')
    variants = {lv: rr.grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
    print('mode', a.mode, 'prior', rr.PRIOR, 'pool', N_POOL, flush=True)
    with mp.get_context('fork').Pool(a.seeds) as pool:
        runs = pool.map(_run, [(s, a.mode, lo, hi, H, E1, variants) for s in range(a.seeds)])
    pickle.dump(dict(runs=runs, lo=lo, hi=hi, features=sc.FEATURE_NAMES, n_heldout=len(H), prior=rr.PRIOR, mode=a.mode, n_pool=N_POOL),
                open(a.out, 'wb'))
    print('wrote', a.out)
