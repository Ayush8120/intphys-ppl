"""Summarize UCB+MIX runs vs random / EIG-A / MIX / UCB at the same betas. Run from project root:
    python explore/ucb/analyze_mix.py"""
import os, pickle, sys
sys.path.insert(0, os.getcwd())
import numpy as np, pandas as pd
import rule_model as rm, run_rules as rr

H = pickle.load(open('data/heldout_interventions.pkl', 'rb'))
HX, Hy = np.array([h['x'] for h in H]), np.array([h['y'] for h in H]); Hp = np.array([h['prop'] for h in H])
PROPS = ['tool', 'ball_x', 'strut_x', 'strut_h', 'cradle_x', 'cradle_h', 'arm_len', 'goal_x', 'goal_h']
files = {'random': 'data/rules_runs.pkl', 'EIG-A': 'data/rules_eig_A.pkl', 'MIX': 'data/rules_eig_MIX.pkl'}
for b in ['0.5', '2.0', '5.0']:
    files[f'UCB b={b}'] = f'explore/ucb/rules_ucb_b{b}.pkl'
for b in ['0.0', '0.5', '2.0', '5.0']:
    if os.path.exists(f'explore/ucb/rules_ucbmix_b{b}.pkl'):
        files[f'UCB+MIX b={b}'] = f'explore/ucb/rules_ucbmix_b{b}.pkl'


def per_seed(d):
    model = rm.RuleListModel(d['lo'], d['hi'], **rr.PRIOR)
    out = []
    for r in sorted(d['runs'], key=lambda r: r['seed']):
        P = rm.predictive(model, r['final_samples'], r['X'], r['y'], HX)
        pt = P[np.arange(len(Hy)), Hy]
        lg = r['log']; lg = lg[lg.step > 0]
        out.append(dict(seed=r['seed'], heldout=r['hist'][-1]['heldout'], grid=r['hist'][-1]['original_grid'],
                        zero=r['transfer'].zero_shot.mean(),
                        **{f'wrong_{q}': (pt[Hp == q] < 1 / 3).mean() for q in ['cradle_x', 'goal_h', 'goal_x']},
                        wrong_all=(pt < 1 / 3).mean(),
                        **{f'pt_{q}': pt[Hp == q].mean() for q in ['cradle_x', 'goal_h', 'goal_x']},
                        **{f'share_{q}': (lg.prop == q).mean() for q in PROPS},
                        eig_share=(lg.how == 'EIG-A').mean() if 'how' in lg else np.nan,
                        fallback=r.get('n_fallback', np.nan)))
    return pd.DataFrame(out).set_index('seed')


R = {k: per_seed(pickle.load(open(f, 'rb'))) for k, f in files.items()}
ms = lambda s: f'{s.mean():+.3f}±{s.std(ddof=1) / np.sqrt(len(s)):.3f}'
m0 = lambda s: f'{s.mean():.3f}±{s.std(ddof=1) / np.sqrt(len(s)):.3f}'
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
rows, drows = [], []
for k, df in R.items():
    rows.append(dict(method=k, heldout=m0(df.heldout), grid=m0(df.grid), zero_shot=m0(df.zero)))
    d = dict(method=k)
    for ref in ['MIX', 'random', 'EIG-A']:
        for c, n in [('heldout', 'held'), ('grid', 'grid'), ('zero', 'zero')]:
            d[f'{n}-{ref}'] = ms(df[c] - R[ref][c])
        d[f'heldwins>{ref}'] = int((df.heldout > R[ref].heldout).sum())
    drows.append(d)
print(pd.DataFrame(rows).to_string(index=False)); print()
print(pd.DataFrame(drows).to_string(index=False)); print()
print(pd.DataFrame({k: df.mean() for k, df in R.items()}).T[[f'share_{q}' for q in PROPS] + ['eig_share', 'fallback']].round(3).to_string()); print()
print(pd.DataFrame({k: df.mean() for k, df in R.items()}).T[['wrong_cradle_x', 'wrong_goal_h', 'wrong_goal_x', 'wrong_all',
      'pt_cradle_x', 'pt_goal_h', 'pt_goal_x']].round(3).to_string())
