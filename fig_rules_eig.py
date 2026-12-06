"""EIG-chosen vs random interventions for rule lists (2026-11-22).
Inputs: data/rules_runs.pkl (random), data/rules_eig_{A,B,MIX}.pkl. Output: figures/rules_eig.png + tables."""
import pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ARMS = [('random', 'data/rules_runs.pkl', '#888888', '--'), ('EIG-A (which rule)', 'data/rules_eig_A.pkl', '#6d28d9', '-'),
        ('EIG-B (rule + bucket θ)', 'data/rules_eig_B.pkl', '#e67e22', '-'), ('MIX (coin: EIG-A or random)', 'data/rules_eig_MIX.pkl', '#27ae60', '-')]
import os, sys
ARMS = [a for a in ARMS if os.path.exists(a[1])]
D = {n: pickle.load(open(f, 'rb'))['runs'] for n, f, _, _ in ARMS}
cps = [h['step'] for h in D['random'][0]['hist']]
ms = lambda a: (a.mean(1), a.std(1) / np.sqrt(a.shape[1]))
fig, axs = plt.subplots(1, 4, figsize=(23, 5.2))
for ax, key, title in [(axs[0], 'heldout', 'held-out random interventions (300)'), (axs[1], 'original_grid', 'Original level grid (603 placements)')]:
    for n, _, c, ls in ARMS:
        a = np.array([[h[key] for h in r['hist']] for r in D[n]]).T; mu, se = ms(a)
        ax.plot(cps, mu, ls, c=c, marker='o', ms=3, label=n); ax.fill_between(cps, mu - se, mu + se, color=c, alpha=0.15)
    ax.axhline(1 / 3, c='k', ls=':', lw=0.8); ax.set_title(f'P(true outcome): {title}', fontsize=10); ax.set_xlabel('interventions'); ax.grid(alpha=0.25)
axs[0].legend(fontsize=8)
# transfer at t = 100
levels = list(D['random'][0]['transfer'].level)
w = 0.84 / len(ARMS); off = lambda j: (j - (len(ARMS) - 1) / 2) * w
for j, (n, _, c, _) in enumerate(ARMS):
    T = pd.concat([r['transfer'] for r in D[n]]).groupby('level')[['zero_shot', 'one_obs']].mean().loc[levels]
    axs[2].bar(np.arange(len(levels)) + off(j), T.zero_shot, w, color=c, label=n)
axs[2].set_xticks(range(len(levels))); axs[2].set_xticklabels(levels, rotation=60, fontsize=7.5)
axs[2].axhline(1 / 3, c='k', ls=':', lw=0.8); axs[2].set_title('transfer to the 10 variants at t = 100: zero-shot P(true)', fontsize=10); axs[2].grid(alpha=0.25, axis='y')
# which property each arm intervenes on
props = sorted(set(pd.concat([r['log'] for r in D['random']]).prop) - {'demo'})
for j, (n, _, c, _) in enumerate(ARMS):
    L = pd.concat([r['log'] for r in D[n]]); L = L[L.prop != 'demo']; f = L.prop.value_counts(normalize=True).reindex(props).fillna(0)
    axs[3].barh(np.arange(len(props)) + off(j), f.values, w, color=c, label=n)
axs[3].set_yticks(range(len(props))); axs[3].set_yticklabels(props, fontsize=8); axs[3].set_title('which property is intervened on (share of 800)', fontsize=10)
axs[3].grid(alpha=0.25, axis='x')
fig.suptitle('Rule lists: how interventions are chosen (8 seeds, mean ± 1 SE; same prior, pool of 200 random candidates)', fontsize=11)
plt.savefig(f'figures/rules_eig.png', dpi=220, bbox_inches='tight', facecolor='white')

print(f"{'arm':36s} {'held-out@100':>12s} {'grid@100':>9s} {'zero-shot':>10s} {'one-obs':>8s} {'v231916 zs':>10s} {'rules':>6s} {'active conds':>12s} {'fallbacks/seed':>14s}")
for n, _, _, _ in ARMS:
    R = D[n]; ho = np.mean([r['hist'][-1]['heldout'] for r in R]); gr = np.mean([r['hist'][-1]['original_grid'] for r in R])
    T = pd.concat([r['transfer'] for r in R]); zs, oo = T.zero_shot.mean(), T.one_obs.mean(); w916 = T[T.level == 'v231916'].zero_shot.mean()
    sz = [r['hist'][-1].get('size') for r in R]; nr = np.mean([s['n_rules_covering'] for s in sz]) if sz[0] else np.nan
    na = np.mean([s['n_conds_active'] for s in sz]) if sz[0] else np.nan
    fb = np.mean([r.get('n_fallback', np.nan) for r in R])
    print(f'{n:36s} {ho:12.3f} {gr:9.3f} {zs:10.3f} {oo:8.3f} {w916:10.3f} {nr:6.2f} {na:12.2f} {fb:14.1f}')
for n in [a[0] for a in ARMS[1:]]:
    L = pd.concat([r['log'] for r in D[n]]); L = L[L.prop != 'demo']
    if 'how' in L and n.startswith('MIX'): print(f"{n}: share of steps by EIG-A {(L.how == 'EIG-A').mean():.3f}")
    print(f'{n}: chosen score mean {L.eig.mean():.3f} vs pool mean {L.eig_pool_mean.mean():.3f}; mean rank of the run candidate {L["rank"].mean():.2f}; '
          f"outcome shares {L.outcome.value_counts(normalize=True).round(3).to_dict()}")
L = pd.concat([r['log'] for r in D['random']]); L = L[L.prop != 'demo']; print('random outcome shares', L.outcome.value_counts(normalize=True).round(3).to_dict())
for n, _, _, _ in ARMS:
    a = np.array([[h['heldout'] for h in r['hist']] for r in D[n]])
    print(f"{n:36s} held-out by checkpoint: " + ' '.join(f'{c}:{v:.3f}' for c, v in zip(cps, a.mean(0))))
