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

rows = []
for ep in sorted(eps["episode_index"].unique()):
    sub = d[d["episode_index"] == ep].sort_values("index")
    a = np.stack(sub["action"].values).astype(np.float32)
    grip = a[:, 5]
    if grip.max() < 30:
        continue
    i0 = np.where(grip > 30)[0][0]
    below = np.where(grip[i0:] < 15)[0]
    if len(below) == 0:
        continue
    ic = i0 + below[0]
    rows.append([ep, ic, a[ic, 0], a[ic, 1], a[ic, 3], a[ic, 4]])

r = np.array(rows)
pan, lift, wflex, wroll = r[:, 2], r[:, 3], r[:, 4], r[:, 5]

print("== pan at closure, 20 deg bins ==")
bins = np.arange(-20, 121, 20)
hist, edges = np.histogram(pan, bins=bins)
for h, e in zip(hist, edges[:-1]):
    print("  %6.0f..%4.0f : %3d  %s" % (e, e + 20, h, "#" * h))

print()
print("== over episode index (blocks of 20) ==")
for s in range(0, len(r), 20):
    blk = r[s:s + 20]
    print("  eps %3d-%3d  pan %6.1f +- %5.1f   lift %6.1f +- %5.1f   wroll %6.1f +- %5.1f"
          % (blk[0, 0], blk[-1, 0], blk[:, 2].mean(), blk[:, 2].std(),
             blk[:, 3].mean(), blk[:, 3].std(), blk[:, 5].mean(), blk[:, 5].std()))

print()
print("== how many agree with the densest band? ==")
for lo, hi in [(20, 80), (30, 80), (35, 75), (40, 70)]:
    m = (pan >= lo) & (pan <= hi) & (np.abs(wroll) < 40)
    print("  pan %3d..%3d deg and |wroll|<40 : %3d episodes" % (lo, hi, m.sum()))
