"""True outcome along the two sweeps through the demo (report Table 3).
    python explore/cutoffs/sweep_truth.py explore/cutoffs/sweep_truth.pkl"""
import os, sys, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import scene as sc, run_rules as rr
wd0 = sc.demo_world()
YS = np.arange(140, 562, 2.0); BX = np.arange(180, 322, 2.0)
def fd(y): return rr.observe(wd0, dict(x=400.0, y=float(y)))
def fb(v): return rr.observe(sc.apply(wd0, 'ball_x', float(v)), sc.DEMO_ACTION)
if __name__ == '__main__':
    with Pool(12) as p: od = p.map(fd, YS); ob = p.map(fb, BX)
    pickle.dump(dict(YS=YS, BX=BX, od=od, ob=ob), open(sys.argv[1], 'wb'))
    from collections import Counter; print(Counter(od), Counter(ob))
    print('drop', [(int(y), o[0]) for y, o in zip(YS, od)][::5]); print('ball', [(int(v), o[0]) for v, o in zip(BX, ob)][::3])
