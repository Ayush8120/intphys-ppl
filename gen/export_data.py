"""Export the random-intervention data for the Gen.jl port (2026-12-06).
Reads data/rules_runs.pkl (the Python random runs) and writes gen/data/:
  common.npz  : lo, hi (prior feature ranges), HX/Hy (300 held-out), GX/Gy (Original grid), feature names
  variants.npz: VX_<level>, Vy_<level> for the 10 variants, plus the levels list
  seed<s>.npz : X, y (demo + 100 interventions, in order), one_obs_k_<level> (the indices Python used for the
                one-observation transfer, recovered from one_obs_detail xy so both ports use the same cases)
Run from the project root:  python gen/export_data.py
"""
import os, pickle, sys
sys.path.insert(0, os.getcwd())
import numpy as np
import run_rules as rr, scene as sc, vt_catapult as vc

os.makedirs('gen/data', exist_ok=True)
base = pickle.load(open('data/rules_runs.pkl', 'rb'))
H = rr.heldout()
E1 = rr.grid_set('Original', 'data/gt_catapult_det.csv')
V = {lv: rr.grid_set(lv, 'data/gt_catapult_variants_det.csv') for lv in vc.VARIANTS}
np.savez('gen/data/common.npz', lo=np.asarray(base['lo'], float), hi=np.asarray(base['hi'], float),
         HX=np.array([h['x'] for h in H], float), Hy=np.array([h['y'] for h in H], np.int64),
         GX=np.asarray(E1[0], float), Gy=np.asarray(E1[1], np.int64), checkpoints=np.array(rr.CHECKPOINTS, np.int64))
np.savez('gen/data/variants.npz', **{f'VX_{lv}': np.asarray(v[0], float) for lv, v in V.items()},
         **{f'Vy_{lv}': np.asarray(v[1], np.int64) for lv, v in V.items()})
open('gen/data/levels.txt', 'w').write('\n'.join(V))
open('gen/data/features.txt', 'w').write('\n'.join(base['features']))
for r in base['runs']:
    ks = {}
    for _, row in r['transfer'].iterrows():
        Vxy = np.asarray(V[row.level][2])
        ks[f'one_obs_k_{row.level}'] = np.array([int(np.where((Vxy == np.array(o['xy'])).all(1))[0][0])
                                                for o in row.one_obs_detail], np.int64)
    np.savez(f'gen/data/seed{r["seed"]}.npz', X=np.asarray(r['X'], float), y=np.asarray(r['y'], np.int64), **ks)
print('exported', len(base['runs']), 'seeds;', 'X', base['runs'][0]['X'].shape, 'held-out', len(H), 'grid', len(E1[1]))
