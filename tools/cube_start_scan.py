import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
# -*- coding: utf-8 -*-
"""扫全部示范：每个 episode 第 0 帧的方块位置，量化起点覆盖范围。

用法: python cube_start_scan.py [--stride 1] [--cam overhead]
输出: scene_checks/cube_start_scan.json + 控制台直方图
"""
import json
import sys
from pathlib import Path

import numpy as np

import scene_overlap as so

HERE = Path(__file__).resolve().parent
DS = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
OUT = HERE.parent / "scene_checks"
CACHE = OUT / "draw_cache"
OUT.mkdir(exist_ok=True)
CACHE.mkdir(exist_ok=True)

TARGET = (175.0, 246.0)     # 评测里那个全体失败的起点


def main():
    stride = 1
    cam = "overhead"
    if "--stride" in sys.argv:
        stride = int(sys.argv[sys.argv.index("--stride") + 1])
    if "--cam" in sys.argv:
        cam = sys.argv[sys.argv.index("--cam") + 1]

    eps = so.load_episodes(DS)
    n_ep = len(eps)
    fps = float(eps.iloc[0].get("fps", 30)) if "fps" in eps.columns else 30.0

    recs = []
    for i in range(0, n_ep, stride):
        ep = eps.iloc[i]
        e = int(ep["episode_index"])
        try:
            fr = so.dataset_frame(DS, ep, cam, 0, CACHE, fps=fps)
        except SystemExit:
            print(f"  ep{e:3d}: 解码失败")
            continue
        mask, c, area, bbox = so.cube_info(fr)
        if c is None:
            px = py = float("nan")
            d = float("nan")
        else:
            px, py = float(c[0]), float(c[1])
            d = float(np.hypot(px - TARGET[0], py - TARGET[1]))
        recs.append(dict(ep=e, x=px, y=py, area=int(area), dist_to_dead=d))
        print(f"  ep{e:3d}  cube=({px:6.1f},{py:6.1f}) area={int(area):5d}  d(死区)={d:6.1f}px",
              flush=True)

    ok = [r for r in recs if not np.isnan(r["x"])]
    print(f"\n检出 {len(ok)}/{len(recs)}")
    if ok:
        xs = np.array([r["x"] for r in ok])
        ys = np.array([r["y"] for r in ok])
        dd = np.array([r["dist_to_dead"] for r in ok])
        print(f"起点范围 x[{xs.min():.0f},{xs.max():.0f}] y[{ys.min():.0f},{ys.max():.0f}]")
        print(f"起点均值 ({xs.mean():.1f},{ys.mean():.1f})  std ({xs.std():.1f},{ys.std():.1f})")
        for R in (40, 60, 80, 100):
            n = int((dd <= R).sum())
            print(f"  距死区起点 <{R:3d}px 的示范: {n:3d}/{len(ok)}  ({100.0*n/len(ok):.0f}%)")
        print("\n起点分布（每行 = y 一格，每列 = x 一格；x 向右、y 向下）:")
        H, xe, ye = np.histogram2d(xs, ys, bins=[8, 6], range=[[100, 400], [80, 320]])
        print("        " + "".join(f"{int(xe[k]):5d}" for k in range(len(xe) - 1)))
        for j in range(H.shape[1]):
            row = "".join(f"{int(v):5d}" for v in H[:, j])
            print(f"  y{int(ye[j]):4d} {row}")
        print(f"  (y 向下增大；格子 {xe[1]-xe[0]:.0f}x{ye[1]-ye[0]:.0f}px)")

    (OUT / "cube_start_scan.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1))
    print(f"\n-> {OUT/'cube_start_scan.json'}")


if __name__ == "__main__":
    main()
