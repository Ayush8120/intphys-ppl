"""Learned catapult cutoffs (report Table 3). Per seed: best-fitting step boundary to the model's own 'predicts catapult'
(argmax of the posterior predictive, 600 final samples) along each sweep; truth from sweep_truth.py.
Run from the repository root after the runs exist:  python explore/cutoffs/cutoffs2.py"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import scene as sc, rule_model as rm, run_rules as rr
SP = 'explore/cutoffs/'
R = ''
ARMS = [('random', 'data/rules_runs.pkl'), ('EIG', 'data/rules_eig_A.pkl'),
        ('MIX', 'data/rules_eig_MIX.pkl'), ('bonus b=0.5', 'explore/ucb/rules_ucb_b0.5.pkl'),
        ('bonus+MIX b=0.5', 'explore/ucb/rules_ucbmix_b0.5.pkl'), ('bonus+MIX b=2', 'explore/ucb/rules_ucbmix_b2.0.pkl'),
        ('bonus+MIX b=5', 'explore/ucb/rules_ucbmix_b5.0.pkl'), ('control b=5', 'explore/ucb/rules_ucbprop_randval_b5.0.pkl')]
T = pickle.load(open(SP + 'sweep_truth.pkl', 'rb')); YS, BX = T['YS'], T['BX']
yd = np.array([rr.LAB[o] for o in T['od']]); yb = np.array([rr.LAB[o] for o in T['ob']])
wd0 = sc.demo_world()
Xd = np.array([sc.features(wd0, dict(x=400.0, y=y)) for y in YS])
Xb = np.array([sc.features(sc.apply(wd0, 'ball_x', v), sc.DEMO_ACTION) for v in BX])

def step_fit(vals, cat, above):
    """cutoff c (midpoint between grid values) minimising mismatches of cat vs (v>c if above else v<c)."""
    cs = np.concatenate([[vals[0] - 1], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1]])
    err = [((vals > c) if above else (vals < c)) != cat for c in cs]
    e = np.array([x.sum() for x in err]); return cs[np.argmin(e)], e.min() / len(vals)
td, _ = step_fit(YS, yd == 1, True); tb, _ = step_fit(BX, yb == 1, False)
print(f'TRUE step boundary: drop {td - 97:.0f} px above arm (tool y {td:.0f}); ball {tb - 300:.0f} px from pivot (ball_x {tb:.0f})')
lowD, lowB = YS < td, BX > tb
res = {}
for name, path in ARMS:
    d = pickle.load(open(R + path, 'rb')); m = rm.RuleListModel(d['lo'], d['hi']); rows = []
    for r in d['runs']:
        S = r['final_samples']
        Pd = rm.predictive(m, S, r['X'], r['y'], Xd); Pb = rm.predictive(m, S, r['X'], r['y'], Xb)
        cd, md = step_fit(YS, Pd.argmax(1) == 1, True); cb, mb = step_fit(BX, Pb.argmax(1) == 1, False)
        rows.append([cd - 97, cb - 300, md, mb, Pd[np.arange(len(yd)), yd].mean(), Pb[np.arange(len(yb)), yb].mean(),
                     Pd[lowD, 1].mean(), Pd[~lowD, 1].mean(), Pb[lowB, 1].mean(), Pb[~lowB, 1].mean()])
    a = np.array(rows); res[name] = a
    ms = lambda j, f='.0f': f"{a[:, j].mean():{f}}±{a[:, j].std(ddof=1)/np.sqrt(len(a)):{f}}"
    print(f"{name:16s} drop cut {ms(0):>8s} P(true) {ms(4, '.2f')} [P(cat) below {ms(6,'.2f')}, above {ms(7,'.2f')}] | "
          f"ball cut {ms(1):>7s} P(true) {ms(5, '.2f')} [P(cat) left {ms(9,'.2f')}, right {ms(8,'.2f')}]")
    print(f"{'':16s} per-seed drop {a[:,0].astype(int).tolist()} misfit {np.round(a[:,2],2).tolist()}")
    print(f"{'':16s} per-seed ball {a[:,1].astype(int).tolist()} misfit {np.round(a[:,3],2).tolist()}")
# paired vs random
for name in res:
    if name == 'random': continue
    for j, lab in [(4, 'drop P(true)'), (5, 'ball P(true)')]:
        dlt = res[name][:, j] - res['random'][:, j]
        print(f"  {name:16s} {lab} vs random {dlt.mean():+.3f} ± {dlt.std(ddof=1)/np.sqrt(len(dlt)):.3f}", end='')
    print()
pickle.dump(dict(res=res, td=td, tb=tb), open(SP + 'cutoffs2.pkl', 'wb'))

# ---- report Table 3: median learned drop cutoff, seeds that never predict catapult, ball error vs truth
top, low = YS[-1] + 1 - 97, BX[0] - 1 - 300          # step_fit's "beyond the sweep" values
print(f"\n{'selection':18s} {'drop median':>11s} {'never':>6s} {'ball median |err|':>18s} {'within 10 px':>12s}")
for name, a in res.items():
    d, b = a[:, 0], a[:, 1]; never = int((d >= top).sum())
    err = np.where(b <= low, 50.0, np.abs(b - (tb - 300)))
    med = '---' if never > len(d) / 2 else f'{np.median(d):.0f}'
    me = np.median(err); mes = '>=50' if me >= 50 else f'{me:.0f}'
    print(f"{name:18s} {med:>11s} {never:>6d} {mes:>18s} {int((err <= 10).sum()):>12d}")
