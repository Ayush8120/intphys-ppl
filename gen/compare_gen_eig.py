"""Gen.jl vs Python for EIG-chosen interventions, modes A and MIX (2026-12-06). Same pools, same coins.
Inputs: data/rules_eig_{A,MIX}.pkl, data/rules_runs.pkl (Python random); gen/results/gen_eig_{A,MIX}_seed<s>[_rep1].json,
gen/results/gen_seed<s>.json (Gen random). Output: figures/gen_vs_python_eig.png + tables.
Run from the project root:  python gen/compare_gen_eig.py
"""
import json, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

S8 = range(8)
pyl = lambda f: pickle.load(open(f, 'rb'))['runs']
gl = lambda pat: [json.load(open(pat.format(s=s))) for s in S8]
R = {('random', 'Python'): pyl('data/rules_runs.pkl'), ('random', 'Gen'): gl('gen/results/gen_seed{s}.json'),
     ('EIG-A', 'Python'): pyl('data/rules_eig_A.pkl'), ('EIG-A', 'Gen'): gl('gen/results/gen_eig_A_seed{s}.json'),
     ('EIG-A', 'Gen rerun'): gl('gen/results/gen_eig_A_seed{s}_rep1.json'),
     ('MIX', 'Python'): pyl('data/rules_eig_MIX.pkl'), ('MIX', 'Gen'): gl('gen/results/gen_eig_MIX_seed{s}.json'),
     ('MIX', 'Gen rerun'): gl('gen/results/gen_eig_MIX_seed{s}_rep1.json')}
COL = {'random': '#888888', 'EIG-A': '#6d28d9', 'MIX': '#27ae60'}; LS = {'Python': '--', 'Gen': '-', 'Gen rerun': ':'}
cps = [h['step'] for h in R[('random', 'Python')][0]['hist']]
A = lambda runs, k: np.array([[h[k] for h in r['hist']] for r in runs])
T = lambda runs, k: np.array([pd.DataFrame(r['transfer'])[k].mean() for r in runs])
LOG = lambda r: pd.DataFrame(r['log']) if isinstance(r['log'], list) else r['log']

fig, axs = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, key, title in [(axs[0], 'heldout', 'held-out random interventions (300)'), (axs[1], 'original_grid', 'Original grid (603)')]:
    for (arm, impl), runs in R.items():
        if impl == 'Gen rerun': continue
        a = A(runs, key); mu, se = a.mean(0), a.std(0) / np.sqrt(len(a))
        ax.plot(cps, mu, LS[impl], c=COL[arm], marker='o', ms=3, label=f'{arm}, {impl}'); ax.fill_between(cps, mu - se, mu + se, color=COL[arm], alpha=0.12)
    ax.axhline(1 / 3, c='k', ls=':', lw=0.8); ax.set_title(f'P(true): {title}', fontsize=10); ax.set_xlabel('interventions'); ax.grid(alpha=0.25)
axs[0].legend(fontsize=8)
props = sorted(set(LOG(R[('random', 'Python')][0]).prop) - {'demo'})
keys = [k for k in R if k[1] != 'Gen rerun' and k != ('random', 'Gen')]; w = 0.8 / len(keys)
for j, k in enumerate(keys):
    L = pd.concat([LOG(r) for r in R[k]]); L = L[L.prop != 'demo']
    f = L.prop.value_counts(normalize=True).reindex(props).fillna(0)
    axs[2].barh(np.arange(len(props)) + (j - len(keys) / 2) * w, f.values, w, color=COL[k[0]], alpha=1.0 if k[1] == 'Python' else 0.55,
                hatch='' if k[1] == 'Python' else '//', label=f'{k[0]}, {k[1]}')
axs[2].set_yticks(range(len(props))); axs[2].set_yticklabels(props, fontsize=8); axs[2].legend(fontsize=7.5)
axs[2].set_title('which property is intervened on (share of 800)', fontsize=10); axs[2].grid(alpha=0.25, axis='x')
fig.suptitle('Rule lists, EIG-chosen interventions: Gen.jl vs Python (same pools and coins; 8 seeds, mean ± 1 SE)', fontsize=11)
plt.savefig(f'figures/gen_vs_python_eig.png', dpi=200, bbox_inches='tight', facecolor='white')

print(f"{'arm':8s} {'impl':10s} {'held-out':>9s} {'grid':>7s} {'zero-shot':>10s} {'one-obs':>8s} {'tool share':>11s} {'fallbacks':>10s}")
for (arm, impl), runs in R.items():
    if arm == 'random' and impl == 'Gen':
        ts = np.nan
    else:
        L = pd.concat([LOG(r) for r in runs]); L = L[L.prop != 'demo']; ts = (L.prop == 'tool').mean()
    fb = np.mean([r.get('n_fallback', np.nan) for r in runs])
    print(f"{arm:8s} {impl:10s} {A(runs, 'heldout')[:, -1].mean():9.3f} {A(runs, 'original_grid')[:, -1].mean():7.3f} "
          f"{T(runs, 'zero_shot').mean():10.3f} {T(runs, 'one_obs').mean():8.3f} {ts:11.3f} {fb:10.1f}")
for arm in ['EIG-A', 'MIX']:
    for key in ['heldout', 'original_grid']:
        p, g, g2 = (A(R[(arm, i)], key)[:, -1] for i in ['Python', 'Gen', 'Gen rerun'])
        print(f'{arm} {key} @100 per seed: mean |Gen-Py| {np.abs(g - p).mean():.3f}, mean |Gen-Gen rerun| {np.abs(g2 - g).mean():.3f}')
# same choices? MIX coins identical -> same 'how' sequence; random steps use identical pools -> identical picks
for arm in ['EIG-A', 'MIX']:
    same_how, same_rand, n_rand, same_eig, n_eig = 0, 0, 0, 0, 0
    for rp, rg in zip(R[(arm, 'Python')], R[(arm, 'Gen')]):
        Lp = LOG(rp); Lp = Lp[Lp.prop != 'demo'].reset_index(drop=True); Lg = LOG(rg)
        if arm == 'MIX': same_how += (Lp.how.values == Lg.how.values).sum()
        for i in range(len(Lg)):
            same = Lp.prop[i] == Lg.prop[i] and Lp.outcome[i] == Lg.outcome[i]
            if Lg.how[i] == 'random': n_rand += 1; same_rand += same
            elif i == 0: n_eig += 1; same_eig += same
    if arm == 'MIX': print(f'MIX: same EIG/random coin sequence {same_how}/800; random-step picks with same property+outcome {same_rand}/{n_rand}')
    print(f'{arm}: first EIG pick (step 1, before data diverge) same property+outcome {same_eig}/{n_eig}')
