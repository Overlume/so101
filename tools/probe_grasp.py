import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import glob
import numpy as np
import pandas as pd

ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"

eps = pd.concat(
    [pd.read_parquet(f) for f in sorted(glob.glob(ROOT + "/meta/episodes/chunk-*/file-*.parquet"))]
)
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(ROOT + "/data/chunk-*/file-*.parquet"))])

names = ["pan", "lift", "elbow", "wflex", "wroll", "grip"]
rows = []
for ep in sorted(eps["episode_index"].unique()):
    sub = d[d["episode_index"] == ep].sort_values("index")
    a = np.stack(sub["action"].values).astype(np.float32)
    grip = a[:, 5]
    if grip.max() < 30:
        continue
    opened = np.where(grip > 30)[0]
    i0 = opened[0]
    below = np.where(grip[i0:] < 15)[0]
    if len(below) == 0:
        continue
    ic = i0 + below[0]
    lo, hi = max(0, ic - 20), min(len(a), ic + 20)
    win = a[lo:hi]
    imin = lo + int(np.argmin(win[:, 1]))
    rows.append([ep, ic, a[ic, 0], a[ic, 1], a[ic, 2], a[ic, 3], a[ic, 4], a[ic, 5], a[imin, 1]])

r = np.array(rows)
print("episodes analysed:", len(r))
print("closure frame: mean %.0f min %.0f max %.0f" % (r[:, 1].mean(), r[:, 1].min(), r[:, 1].max()))
print()
print("pose at closure (deg):")
for j, nm in enumerate(names):
    c = r[:, 2 + j]
    print("  %-6s mean %7.1f std %6.1f min %7.1f max %7.1f" % (nm, c.mean(), c.std(), c.min(), c.max()))
print()
print("lowest lift within +-20f of closure: mean %.1f std %.1f" % (r[:, 8].mean(), r[:, 8].std()))

pol = np.array([52.4, -6.4, 40.4, 58.8, 30.3])
mean = r[:, 2:7].mean(axis=0)
print()
print("policy at its close:  pan %.1f lift %.1f elbow %.1f wflex %.1f wroll %.1f" % tuple(pol))
print("dataset mean:         pan %.1f lift %.1f elbow %.1f wflex %.1f wroll %.1f" % tuple(mean))
print("delta:                pan %+.1f lift %+.1f elbow %+.1f wflex %+.1f wroll %+.1f" % tuple(pol - mean))
