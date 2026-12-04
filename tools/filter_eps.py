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

all_eps = sorted(int(e) for e in eps["episode_index"].unique())
info = {}
for ep in all_eps:
    sub = d[d["episode_index"] == ep].sort_values("index")
    a = np.stack(sub["action"].values).astype(np.float32)
    grip = a[:, 5]
    if grip.max() < 30:
        info[ep] = None
        continue
    i0 = np.where(grip > 30)[0][0]
    below = np.where(grip[i0:] < 15)[0]
    info[ep] = None if len(below) == 0 else (a[i0 + below[0], 0], a[i0 + below[0], 4])

for lo, hi, wr in [(40, 70, 30), (35, 70, 30), (30, 75, 35), (35, 75, 40)]:
    keep = [e for e in all_eps if info[e] is not None and lo <= info[e][0] <= hi and abs(info[e][1]) <= wr]
    print("keep pan %d..%d |wroll|<=%d -> %3d episodes" % (lo, hi, wr, len(keep)))

lo, hi, wr = 35, 70, 30
keep = [e for e in all_eps if info[e] is not None and lo <= info[e][0] <= hi and abs(info[e][1]) <= wr]
drop = [e for e in all_eps if e not in keep]
print()
print("KEEP (%d):" % len(keep))
print(keep)
print()
print("DELETE (%d):" % len(drop))
print(drop)
print()
with open(".//keep_eps.txt", "w") as f:
    f.write(str(keep))
