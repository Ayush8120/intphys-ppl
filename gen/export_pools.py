"""Candidate pools for the Gen EIG loop (2026-12-06; user choice: precompute, no live bridge).
run_rules_eig.py draws each step's pool of 200 random interventions from rng = default_rng(seed), and that rng is used
for nothing else during the loop, so the pools do not depend on the model: regenerating them reproduces exactly the
pools the Python EIG runs saw. Every valid candidate is simulated once here; Julia then runs the loop alone.
Writes gen/data/pool_seed<s>.npz:
  X (all candidates stacked, features), y (0..2; -1 = simulation invalid, -2 = outcome 'other'), step (1..100),
  prop (index into props.txt), demo_X, demo_y, coin (MIX: default_rng(20000 + seed).random() per step),
  one_obs_k_<level> (the rng.choice Python makes after the loop for the one-observation transfer)
Check: each intervention the Python EIG-A / MIX runs added must be in that step's pool with the same outcome.
Usage (project root):  python gen/export_pools.py <seed>
"""
import os, pickle, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np
import run_rules as rr, run_rules_eig as re_, scene as sc, vt_catapult as vc

seed = int(sys.argv[1])
rng = np.random.default_rng(seed); rng_c = np.random.default_rng(20_000 + seed)
wd0 = sc.demo_world(); o0 = rr.observe(wd0, sc.DEMO_ACTION)
PROPS = []
Xs, ys, steps, props, coins = [], [], [], [], []
for t in range(1, rr.N_INTERVENTIONS + 1):
    for _ in range(re_.N_POOL):
        p, v, wd, a = sc.sample_intervention(rng, wd0)
        if not sc.scene_valid(wd):
            continue
        o = rr.observe(wd, a)
        if p not in PROPS: PROPS.append(p)
        Xs.append(sc.features(wd, a)); ys.append(-1 if o is None else -2 if o == 'other' else rr.LAB[o])
        steps.append(t); props.append(PROPS.index(p))
    coins.append(rng_c.random())
V = {lv: rr.grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
ks = {f'one_obs_k_{lv}': np.asarray(rng.choice(len(Vy), size=min(rr.N_TRANSFER_OBS, len(Vy)), replace=False), np.int64)
      for lv, (VX, Vy, Vxy) in V.items()}
X, y, steps = np.array(Xs, float), np.array(ys, np.int64), np.array(steps, np.int64)
np.savez(f'gen/data/pool_seed{seed}.npz', X=X, y=y, step=steps, prop=np.array(props, np.int64),
         demo_X=np.asarray(sc.features(wd0, sc.DEMO_ACTION), float), demo_y=np.int64(rr.LAB[o0]),
         coin=np.array(coins), **ks)
open(f'gen/data/props_seed{seed}.txt', 'w').write('\n'.join(PROPS))

# ---- check against the Python EIG runs
for mode in ['A', 'MIX']:
    r = pickle.load(open(f'data/rules_eig_{mode}.pkl', 'rb'))['runs'][seed]
    bad = 0
    for t in range(1, rr.N_INTERVENTIONS + 1):
        m = steps == t
        hit = np.where(np.all(np.isclose(X[m], r['X'][t]), 1) & (y[m] == r['y'][t]))[0]
        bad += len(hit) == 0
    kbad = sum(not np.array_equal(sorted(ks[f'one_obs_k_{row.level}']),
                                  sorted(int(np.where((np.asarray(V[row.level][2]) == np.array(o['xy'])).all(1))[0][0]) for o in row.one_obs_detail))
               for _, row in r['transfer'].iterrows())
    print(f'seed {seed} {mode}: Python choices missing from the pools {bad}/100; one-obs case sets differing {kbad}/10')
print(f'seed {seed}: {len(y)} candidates, invalid {(y == -1).sum()}, other {(y == -2).sum()}')
