import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""量每条示范开头的静止段长度：action 从第 0 帧开始，多久才真正动起来。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "./")
import pose_compare as pc

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0   # 度

d = pc.load_data(ROOT)
lens = []
for ep, g in d.groupby("episode_index"):
    a = np.vstack([np.asarray(v, dtype=float) for v in g.sort_values("frame_index")["action"].to_numpy()])
    ref = a[0]
    cum = np.abs(a - ref).max(axis=1)
    idx = np.where(cum > THRESH)[0]
    lens.append(int(idx[0]) if len(idx) else len(a))

lens = np.array(lens)
print(f"阈值 {THRESH}°  共 {len(lens)} 集")
print(f"静止段长度: 均值 {lens.mean():.1f}  中位 {np.median(lens):.0f}  "
      f"p10 {np.percentile(lens,10):.0f}  p90 {np.percentile(lens,90):.0f}  "
      f"最大 {lens.max()}")
print(f"分布: " + "  ".join(f"{v}帧×{int((lens==v).sum())}" for v in np.unique(lens)[:15]))
print(f"\n如果 n_exec <= 静止段, 每次重规划只能前进 (n_exec - 静止段) 步")
for ne in (20, 30, 40, 45, 50, 60):
    adv = max(0, ne - int(np.median(lens)))
    print(f"  n_exec={ne:2d} -> 每周期净前进 {adv:2d} 帧, 占空比 {adv/ne*100:4.0f}%")
