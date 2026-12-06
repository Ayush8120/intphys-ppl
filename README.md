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

`figures/` holds the outputs of all of the above as committed.
