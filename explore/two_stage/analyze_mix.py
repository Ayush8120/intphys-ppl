"""MIX vs 2s-argmin vs 2s-argmin+MIX (and random) at step 100; fallback steps."""
import os, pickle, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import numpy as np, pandas as pd
import rule_model as rm, run_rules as rr, scene as sc

H = pickle.load(open('data/heldout_interventions.pkl', 'rb'))
HX, Hy, Hp = np.array([h['x'] for h in H]), np.array([h['y'] for h in H]), np.array([h['prop'] for h in H])
files = {'random': 'data/rules_runs.pkl', 'MIX': 'data/rules_eig_MIX.pkl', '2s_argmin': 'explore/two_stage/rules_2s_argmin.pkl',
         '2s_argmin+MIX': 'explore/two_stage/rules_2s_argmin_mix.pkl'}
res, share, wrong, fb = {}, {}, {}, {}
for name, f in files.items():
    D = pickle.load(open(f, 'rb')); model = rm.RuleListModel(D['lo'], D['hi'], **D.get('prior', rr.PRIOR))
    rows, logs, w = [], [], []
    for r in sorted(D['runs'], key=lambda r: r['seed']):
        h = [x for x in r['hist'] if x['step'] == 100][0]
        rows.append(dict(seed=r['seed'], heldout=h['heldout'], grid=h['original_grid'], zero=r['transfer'].zero_shot.mean()))
        L = r['log'][r['log'].step > 0].copy(); L['seed'] = r['seed']; logs.append(L)
        P = rm.predictive(model, r['final_samples'], r['X'], r['y'], HX); pt = P[np.arange(len(Hy)), Hy]
        w.append({p: float((pt[Hp == p] < 1 / 3).mean()) for p in ['cradle_x', 'goal_h']})
    L = pd.concat(logs)
    res[name] = pd.DataFrame(rows).set_index('seed')
    share[name] = L.prop.value_counts(normalize=True).reindex(sc.PROPS).fillna(0)
    wrong[name] = pd.DataFrame(w).mean()
    if 'rank' in L:
        L['how'] = L.get('how', name); L['fb'] = L['rank'] > 0
        fb[name] = L
ms = lambda s: f'{s.mean():.3f} ± {s.std(ddof=1) / np.sqrt(len(s)):.3f}'
print(pd.DataFrame({n: {c: ms(d[c]) for c in d} for n, d in res.items()}).T.to_string())
print('\npaired difference (variant - ref), mean ± SE; wins/8')
for n in ['2s_argmin', '2s_argmin+MIX']:
    for ref in ['MIX', 'random', '2s_argmin']:
        if ref == n: continue
        d = res[n] - res[ref]
        print(f'  {n:14s} - {ref:9s}: ' + '  '.join(f'{c} {ms(d[c])} ({(d[c] > 0).sum()}/8)' for c in d))
print('\nshare of interventions per property (%)'); print((pd.DataFrame(share) * 100).round(1).to_string())
print('\nheld-out wrong rate (P(true)<1/3)'); print(pd.DataFrame(wrong).round(3).to_string())
print('\nsteps with any fallback (rank > 0): per seed mean, by step type; rank on random steps = candidates skipped in pool order')
for n, L in fb.items():
    g = L.groupby(['how', 'seed']).fb.agg(['sum', 'size']).groupby('how').mean()
    print(f'  {n}:', '; '.join(f'{h}: {r["sum"]:.1f} of {r["size"]:.1f} steps' for h, r in g.iterrows()))
    print('    by property (% of that property\'s steps with fallback):',
          (L.groupby('prop').fb.mean() * 100).reindex(sc.PROPS).round(0).to_dict())
