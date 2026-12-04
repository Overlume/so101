import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import csv, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])
rows = list(csv.DictReader(open(d / "trials.csv")))
PX = 13.3
succ = [r for r in rows if r["verdict"] == "SUCCESS"]
first = [r for r in succ if int(r["attempts"]) == 1]
print(f"总试验 {len(rows)}   最终成功 {len(succ)} = {len(succ)/len(rows)*100:.0f}%")
print(f"首轮成功(attempts==1) {len(first)} = {len(first)/len(rows)*100:.0f}%")
att = [int(r["attempts"]) for r in rows]
print(f"尝试次数分布: {att}  平均 {np.mean(att):.2f}")

dist = np.array([float(r["dist_px"]) for r in succ])
dx = np.array([float(r["end_x"]) - 321.8 for r in succ])
dy = np.array([float(r["end_y"]) - 325.0 for r in succ])
print(f"\n落点(成功样本 n={len(succ)}):")
print(f"  直线距离 均值 {dist.mean():.1f}px = {dist.mean()/PX:.2f}cm  中位 {np.median(dist):.1f}px  最大 {dist.max():.1f}px")
print(f"  dx 均值 {dx.mean():+.1f}px (σ {dx.std():.1f})   dy 均值 {dy.mean():+.1f}px (σ {dy.std():.1f})")
print(f"  |均值得偏离|: {np.hypot(dx.mean(), dy.mean())/PX:.2f}cm   系统偏差是否存在: "
      f"{'否' if np.hypot(dx.mean(), dy.mean()) < dist.mean()*0.6 else '是'}")

dur = np.array([float(r["duration_s"]) for r in rows])
print(f"\n耗时: 均值 {dur.mean():.1f}s  中位 {np.median(dur):.1f}s  min {dur.min():.0f}  max {dur.max():.0f}")
sx = np.array([float(r["start_x"]) for r in rows]); sy = np.array([float(r["start_y"]) for r in rows])
print(f"起点范围 x[{sx.min():.0f},{sx.max():.0f}] y[{sy.min():.0f},{sy.max():.0f}]")

# 按起点粗分 x<204 -> P1 附近, else P4
p1 = [r for r in succ if float(r["start_x"]) > 210]
p4 = [r for r in succ if float(r["start_x"]) < 195]
for name, g in (("P1侧", p1), ("P4侧", p4)):
    if g:
        dd = np.array([float(r["dist_px"]) for r in g])
        print(f"  {name}: n={len(g)} dist 均值 {dd.mean():.1f}px")
print(f"\narm_err>100 的成功样本: {[(r['trial'], r['arm_err']) for r in succ if float(r['arm_err'])>100]}")
