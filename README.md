# Learning causal relations from interventions: rule lists on the Virtual Tools Catapult

CS6983 (probabilistic programming) course project. An agent intervenes on one property of the Virtual Tools
*Catapult* scene at a time (tool position, ball position, supports, arm length, goal), observes the outcome of the
ball (**stationary / catapult / rolling**), and learns a Bayesian rule list over 21 scene relations that predicts
outcomes for new actions and for 10 structural variants of the level.

Interactive explainer of the model (built by hand on a toy example): https://ayush8120.github.io/intphys-ppl/ (`index.html`).

## Code

| file | what it does |
|---|---|
| `vt_catapult.py` | simulate a tool placement on the Catapult level or a variant; parse the ball's motion into an outcome |
| `scene.py` | random single-property interventions and the 21 relational features |
| `rule_model.py` | rule-list prior, Dirichlet-categorical likelihood, Metropolis–Hastings sampler |
| `test_rule_model.py` | sampler vs exact enumeration on a small problem |
| `run_rules.py` | experiment 1: demo + 100 random interventions, 8 seeds; held-out, Original-grid and transfer scores |
| `run_rules_eig.py` | experiment 2: interventions chosen by expected information gain (EIG-A, EIG-B, or a 50/50 EIG-A/random mix) |
| `fig_report.py` | every figure of the M2 report (+ the learned-rules table) from experiment 1 |
| `fig_rules_eig.py` | experiment 2 figure and tables |
| `01_catapult_ground_truth.ipynb`, `02_catapult_variants_test.ipynb` | ground-truth outcome for every tool placement on the Original level and the 10 variants |
| `04_rule_lists.ipynb` | walk-through of experiment 1's results |
| `gen/` | the same model and both experiments in **Gen.jl** (see below) |

## Requirements

- Python 3.10 with numpy, scipy, pandas, matplotlib, pygame and pymunk (tested: Python 3.10.20, numpy 1.26.4,
  pymunk 6.4.0, pygame 2.6.1).
- The Virtual Tools environment (`pyGameWorld`) and the Catapult variant levels. `vt_catapult.py` expects a checkout
  named `gen-tool-use` next to this repository, containing `tool-games/environment` and
  `few-shot-learner/virtual-tools-backbone/virtualtools/trials/Original/Catapult`; set `GEN_TOOL_USE=/path/to/it`
  if it is elsewhere.
- For `gen/`: Julia (tested 1.13.4) and Gen.jl 0.4.9, pinned in `gen/Manifest.toml`
  (`julia --project=gen -e 'using Pkg; Pkg.instantiate()'`).

## Reproducing the results (run from the repository root)

```bash
# ground truth (writes data/gt_catapult_det.csv, data/gt_catapult_variants_det.csv)
jupyter nbconvert --execute --to notebook --inplace 01_catapult_ground_truth.ipynb 02_catapult_variants_test.ipynb

# M2 report: experiment 1 + all its figures and tables
python test_rule_model.py                 # sampler vs exact enumeration
python run_rules.py --seeds 8             # data/rules_runs.pkl
python fig_report.py                      # figures/trajectories, variants_grid, rules_*.png, rules_learned.txt

# experiment 2: EIG-chosen interventions (same prior, seeds and pools of 200 candidates)
for m in A B MIX; do python run_rules_eig.py --mode $m --out data/rules_eig_$m.pkl; done
python fig_rules_eig.py                   # figures/rules_eig.png + tables
```

Results after 100 interventions (8 seeds), mean probability given to the true outcome:

| interventions chosen by | held-out random scenes | Original grid | 10 variants, zero-shot |
|---|---|---|---|
| random | 0.740 | 0.589 | 0.498 |
| EIG-A (which rule list) | 0.537 | 0.687 | 0.600 |
| EIG-B (rule list + bucket frequencies) | 0.528 | 0.681 | 0.568 |
| coin flip: EIG-A or random | 0.710 | 0.669 | 0.573 |

## Final report: coverage fixes, learned cutoffs, added figures (`explore/`)

Run from the repository root, after experiments 1 and 2 above (`data/rules_runs.pkl`, `data/rules_eig_{A,MIX}.pkl`).
"EIG" in the final report is mode A of `run_rules_eig.py`.

| file | what it does |
|---|---|
| `explore/ucb/run_ucb.py` | EIG + coverage bonus β/√(1 + n_property) |
| `explore/ucb/run_ucbmix.py` | the same on the heads steps of MIX (same coins); β = 0 reproduces MIX |
| `explore/ucb/run_ucbprop_randval.py` | control: the bonus picks the property, the value is random |
| `explore/two_stage/run_two_stage.py`, `run_two_stage_mix.py` | least-tested property first, then EIG within it (alone / with MIX) |
| `explore/ucb/analyze_proprv.py`, `explore/ucb/analyze_mix.py`, `explore/two_stage/analyze_mix.py` | the numbers of report Table 2 |
| `explore/cutoffs/sweep_truth.py`, `explore/cutoffs/cutoffs2.py` | true vs learned catapult cutoffs along two sweeps (report Table 3) |
| `explore/figs/fig_report_final.py` (uses `explore/figs/fig_extra.py`) | the figures added in the final report |

```bash
# report Table 2 (each run: 8 seeds)
for b in 0.5 2 5; do
  python explore/ucb/run_ucb.py     --beta $b --out explore/ucb/rules_ucb_b$(printf %.1f $b).pkl
  python explore/ucb/run_ucbmix.py  --beta $b --out explore/ucb/rules_ucbmix_b$(printf %.1f $b).pkl
done
for b in 2 5; do python explore/ucb/run_ucbprop_randval.py --beta $b --out explore/ucb/rules_ucbprop_randval_b$(printf %.1f $b).pkl; done
python explore/two_stage/run_two_stage.py --stage1 argmin --out explore/two_stage/rules_2s_argmin.pkl
python explore/two_stage/run_two_stage_mix.py --out explore/two_stage/rules_2s_argmin_mix.pkl
python explore/ucb/analyze_proprv.py; python explore/ucb/analyze_mix.py; python explore/two_stage/analyze_mix.py

# report Table 3
python explore/cutoffs/sweep_truth.py explore/cutoffs/sweep_truth.pkl
python explore/cutoffs/cutoffs2.py

# figures added in the final report (other_case, rules_transfer_zs, eig_curves_report, intervened_props_report, eig_where)
python explore/figs/fig_report_final.py
```

## Gen.jl port (`gen/`)

The model is a Gen generative function (rule list → Pólya-urn outcomes, i.e. the bucket frequencies integrated out);
inference is the same seven MH moves written as one Gen proposal plus one involution (involutive MCMC), so Gen
computes every acceptance ratio. Scripts that read Python outputs are run from the repository root; Julia scripts
from inside `gen/`.

```bash
python gen/export_data.py && python gen/export_test_hyps.py && python gen/export_test_eig.py
(cd gen && julia --project=. test_gen.jl)                       # T1-T4: scores = Python, involution round trip,
                                                               # exact cutoff move, prior recovery
for s in 0 1 2 3 4 5 6 7; do python gen/export_pools.py $s; done    # the exact candidate pools of experiment 2
cd gen
for s in 0 1 2 3 4 5 6 7; do julia --project=. run_gen.jl $s; julia --project=. run_gen.jl $s 1; done
for m in A MIX; do for s in 0 1 2 3 4 5 6 7; do julia --project=. run_gen_eig.jl $s $m; julia --project=. run_gen_eig.jl $s $m 1; done; done
cd .. && python gen/compare_gen.py && python gen/compare_gen_eig.py   # figures/gen_vs_python*.png
```

### Gen vs Python

**Checks** (`gen/test_gen.jl`):

| test | result |
|---|---|
| T1 | Gen's score equals the Python log prior + log likelihood on 500 random hypotheses (max difference 2e-13). |
| T2 | Gen's involution round-trip check passes for 5000 steps. |
| T3 | The Gibbs cutoff move's log acceptance ratio is 0 to within 1e-13. |
| T4 | With no data, the chain recovers the prior (largest gap 0.004 in P(m)). |
| T5 | Gen's EIG-A equals Python's exactly on 300 candidates and 600 samples. |

**Random interventions** (same data and schedule, 8 seeds, about 31 s per seed in Gen;
`figures/gen_vs_python.png`). Mean P(true outcome) at step 100:

| | Python | Gen | Gen, second run |
|---|---|---|---|
| held-out | 0.740 | 0.749 | 0.736 |
| Original grid | 0.589 | 0.582 | 0.578 |
| zero-shot, 10 variants | 0.498 | 0.499 | 0.494 |

Per seed, Gen differs from Python by about as much as Gen differs from its own rerun:
mean |Gen - Python| on held-out = 0.014, and mean |Gen - Gen rerun| = 0.014.

**EIG-chosen interventions** (`figures/gen_vs_python_eig.png`; same 200-candidate pools, regenerated and
simulated once per seed).

Before any EIG choice differs, the two implementations match step for step:
- MIX coin sequence: identical in 800/800 steps;
- picks on MIX's random steps: identical in 407/407;
- step-1 EIG picks: identical in 8/8 seeds for EIG-A and 4/4 for MIX.

Mean P(true outcome) at step 100:

| | Python | Gen | Gen, second run |
|---|---|---|---|
| EIG-A, held-out | 0.537 | 0.489 | 0.494 |
| EIG-A, Original grid | 0.687 | 0.709 | 0.725 |
| EIG-A, zero-shot | 0.600 | 0.604 | 0.574 |
| MIX, held-out | 0.710 | 0.734 | 0.737 |
| MIX, Original grid | 0.669 | 0.651 | 0.656 |

Paired by seed (mean of the two Gen runs minus Python), no difference is significant at 0.05:

| | held-out | Original grid |
|---|---|---|
| EIG-A | -0.046 (p = 0.086) | +0.030 (p = 0.32) |
| MIX | +0.026 (p = 0.23) | -0.016 (p = 0.47) |

Once one EIG choice differs, the two runs follow different trajectories. Python has only one run per seed, so its own
run-to-run spread is not measured. The qualitative results are the same in both implementations:
- EIG-A scores above random on the grid and below random on held-out;
- MIX falls between them;
- EIG-A spends 40-45% of its interventions on the tool.

`figures/` holds the outputs of all of the above as committed.
