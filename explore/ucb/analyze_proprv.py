"""Compare 'UCB-property, random value' vs pure UCB / UCB+MIX (same beta), MIX, random, EIG-A. Run from project root:
    python explore/ucb/analyze_proprv.py"""
import os, pickle, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import numpy as np, pandas as pd
import rule_model as rm, run_rules as rr, scene as sc

H = pickle.load(open('data/heldout_interventions.pkl', 'rb'))
HX, Hy = np.array([h['x'] for h in H]), np.array([h['y'] for h in H]); Hp = np.array([h['prop'] for h in H])
PROPS = ['tool'] + sc.SCENE_PROPS
wd0 = sc.demo_world()
RANGE = {q: sc.prop_range(q, wd0) for q in sc.SCENE_PROPS}
BETAS = ['0.5', '2.0', '5.0']
files = {'random': 'data/rules_runs.pkl', 'EIG-A': 'data/rules_eig_A.pkl', 'MIX': 'data/rules_eig_MIX.pkl'}
for b in BETAS:
    files[f'UCB b={b}'] = f'explore/ucb/rules_ucb_b{b}.pkl'
    files[f'UCB+MIX b={b}'] = f'explore/ucb/rules_ucbmix_b{b}.pkl'
    files[f'UCBprop-randval b={b}'] = f'explore/ucb/rules_ucbprop_randval_b{b}.pkl'
files = {k: f for k, f in files.items() if os.path.exists(f)}


def pos(lg):
    """|value - range midpoint| / half-range for 1-D scene properties (0 = middle, 1 = boundary; uniform -> 0.5)."""
    lg = lg[lg.prop.isin(sc.SCENE_PROPS)]
    lo = lg.prop.map(lambda q: RANGE[q][0]); hi = lg.prop.map(lambda q: RANGE[q][1])
    return pd.Series((lg.value.astype(float) - (lo + hi) / 2).abs() / ((hi - lo) / 2), index=lg.index), lg.prop


def per_seed(d):
    model = rm.RuleListModel(d['lo'], d['hi'], **rr.PRIOR)
    out, P_all = [], []
    for r in sorted(d['runs'], key=lambda r: r['seed']):
        P = rm.predictive(model, r['final_samples'], r['X'], r['y'], HX)
        pt = P[np.arange(len(Hy)), Hy]
        lg = r['log']; lg = lg[lg.step > 0]
        z, zp = pos(lg)
        out.append(dict(seed=r['seed'], heldout=r['hist'][-1]['heldout'], grid=r['hist'][-1]['original_grid'],
                        zero=r['transfer'].zero_shot.mean(), wrong_all=(pt < 1 / 3).mean(),
                        **{f'wrong_{q}': (pt[Hp == q] < 1 / 3).mean() for q in ['cradle_x', 'goal_h', 'goal_x']},
                        **{f'pt_{q}': pt[Hp == q].mean() for q in ['cradle_x', 'goal_h', 'goal_x']},
                        **{f'share_{q}': (lg.prop == q).mean() for q in PROPS},
                        fallback=r.get('n_fallback', np.nan)))
        P_all.append(pd.DataFrame(dict(seed=r['seed'], prop=zp, pos=z)))
    return pd.DataFrame(out).set_index('seed'), pd.concat(P_all)


R, POS = {}, {}
for k, f in files.items():
    R[k], POS[k] = per_seed(pickle.load(open(f, 'rb')))
ms = lambda s: f'{s.mean():+.3f}±{s.std(ddof=1) / np.sqrt(len(s)):.3f}'
m0 = lambda s: f'{s.mean():.3f}±{s.std(ddof=1) / np.sqrt(len(s)):.3f}'
pd.set_option('display.width', 320); pd.set_option('display.max_columns', 40)
print(pd.DataFrame([dict(method=k, heldout=m0(df.heldout), grid=m0(df.grid), zero_shot=m0(df.zero)) for k, df in R.items()]).to_string(index=False))
print('\npaired-by-seed differences of UCBprop-randval (method - ref, mean ± SE; wins = seeds with higher held-out)')
rows = []
for b in BETAS:
    k = f'UCBprop-randval b={b}'
    if k not in R: continue
    for ref in [f'UCB b={b}', f'UCB+MIX b={b}', 'MIX', 'random']:
        rows.append(dict(method=k, ref=ref, **{n: ms(R[k][c] - R[ref][c]) for c, n in [('heldout', 'd_held'), ('grid', 'd_grid'), ('zero', 'd_zero')]},
                         wins=int((R[k].heldout > R[ref].heldout).sum()),
                         d_pt_cradle_x=ms(R[k].pt_cradle_x - R[ref].pt_cradle_x)))
print(pd.DataFrame(rows).to_string(index=False))
print('\nproperty shares')
print(pd.DataFrame({k: df.mean() for k, df in R.items()}).T[[f'share_{q}' for q in PROPS] + ['fallback']].round(3).to_string())
print('\nwrong-rate (P(true)<1/3) and mean P(true) on held-out scenes, by changed property')
print(pd.DataFrame({k: df.mean() for k, df in R.items()}).T[['wrong_cradle_x', 'wrong_goal_h', 'wrong_goal_x', 'wrong_all',
      'pt_cradle_x', 'pt_goal_h', 'pt_goal_x']].round(3).to_string())
print('\nvalue position |v - mid| / half-range of tested 1-D scene-property values (pooled over seeds; uniform = 0.5)')
print('  frac_edge = share with position > 0.9 (uniform = 0.1)')
rows = []
for k, P in POS.items():
    per_seed_mean = P.groupby('seed').pos.mean()
    d = dict(method=k, n=len(P), pooled=P.pos.mean(), seedSE=per_seed_mean.std(ddof=1) / np.sqrt(len(per_seed_mean)),
             frac_edge=(P.pos > 0.9).mean())
    for q in ['cradle_x', 'goal_x', 'goal_h', 'strut_x', 'arm_len']:
        s = P.pos[P.prop == q]; d[q] = f'{s.mean():.2f} (n={len(s)})'
    rows.append(d)
print(pd.DataFrame(rows).round(3).to_string(index=False))
hv = pd.DataFrame(dict(prop=Hp)); hv = hv[hv.prop.isin(sc.SCENE_PROPS)]
hpos = [abs(h['value'] - sum(RANGE[h['prop']]) / 2) / ((RANGE[h['prop']][1] - RANGE[h['prop']][0]) / 2) for h in H if h['prop'] in RANGE]
print(f'held-out scenes: pooled position {np.mean(hpos):.3f}, frac_edge {np.mean(np.array(hpos) > 0.9):.3f}, n={len(hpos)}')
