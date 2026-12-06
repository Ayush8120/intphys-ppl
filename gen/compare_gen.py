"""Gen.jl port vs the Python sampler on the same random-intervention data (2026-12-06).
Inputs: data/rules_runs.pkl (Python), gen/results/gen_seed<s>.json (Gen), gen/results/gen_seed<s>_rep1.json (Gen,
other MCMC randomness = how much a rerun alone moves the numbers). Output: figures/gen_vs_python.png + table.
Run from the project root:  python gen/compare_gen.py
"""
import json, pickle
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

py = pickle.load(open('data/rules_runs.pkl', 'rb'))['runs']
g0 = [json.load(open(f'gen/results/gen_seed{s}.json')) for s in range(8)]
g1 = [json.load(open(f'gen/results/gen_seed{s}_rep1.json')) for s in range(8)]
cps = [h['step'] for h in py[0]['hist']]
A = lambda R, k, gen: np.array([[h[k] for h in r['hist']] for r in R])        # (seeds, checkpoints)
arms = [('Python MH', py, False, '#555555', '--'), ('Gen.jl', g0, True, '#6d28d9', '-'), ('Gen.jl, rerun', g1, True, '#a78bfa', ':')]

fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
for ax, key, title in [(axs[0], 'heldout', 'held-out random interventions (300)'), (axs[1], 'original_grid', 'Original grid (603)')]:
    for n, R, _, c, ls in arms:
        a = A(R, key, 0); mu, se = a.mean(0), a.std(0) / np.sqrt(len(a))
        ax.plot(cps, mu, ls, c=c, marker='o', ms=3, label=n); ax.fill_between(cps, mu - se, mu + se, color=c, alpha=0.15)
    ax.axhline(1 / 3, c='k', ls=':', lw=0.8); ax.set_title(f'P(true): {title}', fontsize=10); ax.set_xlabel('interventions'); ax.grid(alpha=0.25)
axs[0].legend(fontsize=9)
# per-seed scatter at t = 100
for key, mk in [('heldout', 'o'), ('original_grid', 's')]:
    axs[2].scatter(A(py, key, 0)[:, -1], A(g0, key, 0)[:, -1], marker=mk, c='#6d28d9', label=f'{key}: Gen vs Python')
    axs[2].scatter(A(g0, key, 0)[:, -1], A(g1, key, 0)[:, -1], marker=mk, facecolors='none', edgecolors='#888', label=f'{key}: Gen vs Gen rerun')
lim = [0.45, 0.85]; axs[2].plot(lim, lim, 'k:', lw=0.8); axs[2].set_xlim(lim); axs[2].set_ylim(lim)
axs[2].set_title('per seed at t = 100', fontsize=10); axs[2].legend(fontsize=7.5); axs[2].grid(alpha=0.25)
fig.suptitle('Rule lists: Gen.jl port vs Python sampler, same data (8 seeds, mean ± 1 SE)', fontsize=11)
plt.savefig(f'figures/gen_vs_python.png', dpi=200, bbox_inches='tight', facecolor='white')

print(f"{'metric @100':22s} {'Python':>8s} {'Gen':>8s} {'Gen rerun':>10s} {'mean|Gen-Py|':>13s} {'mean|Gen-Gen2|':>15s}")
def row(name, a, b, c):
    print(f'{name:22s} {a.mean():8.3f} {b.mean():8.3f} {c.mean():10.3f} {np.abs(b - a).mean():13.3f} {np.abs(c - b).mean():15.3f}')
for key in ['heldout', 'original_grid', 'n_rules']:
    row(key, A(py, key, 0)[:, -1], A(g0, key, 0)[:, -1], A(g1, key, 0)[:, -1])
T = lambda R, k: np.array([pd.DataFrame(r['transfer'])[k].mean() for r in R])
for key in ['zero_shot', 'one_obs']:
    row(key, T(py, key), T(g0, key), T(g1, key))
print('all checkpoints, held-out: mean |Gen-Py| %.3f, mean |Gen-Gen2| %.3f' %
      (np.abs(A(g0, 'heldout', 0) - A(py, 'heldout', 0)).mean(), np.abs(A(g1, 'heldout', 0) - A(g0, 'heldout', 0)).mean()))
print('held-out by checkpoint (Python / Gen):', ' '.join(f'{c}:{a:.3f}/{b:.3f}' for c, a, b in zip(cps, A(py, 'heldout', 0).mean(0), A(g0, 'heldout', 0).mean(0))))
u_py = np.array([r['hist'][-1]['usage'] for r in py]).mean(0); u_g = np.array([r['hist'][-1]['usage'] for r in g0]).mean(0)
names = open('gen/data/features.txt').read().split('\n')
top = np.argsort(-u_py)[:6]
print('feature usage @100, top 6 under Python (Python / Gen):', ', '.join(f'{names[i]} {u_py[i]:.2f}/{u_g[i]:.2f}' for i in top))
print('seconds per seed, Gen:', np.mean([r['seconds'] for r in g0]).round(1))
