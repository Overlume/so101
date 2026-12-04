import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
# -*- coding: utf-8 -*-
"""摆方块时用：拍一张实时 overhead，告诉你方块现在是几号点、偏多少。

用法:
  python where_is_cube.py            # 拍一张，报告最近的编号点
  python where_is_cube.py --watch    # 每秒拍一张，连续报（可以边挪边看）
输出:
  scene_checks/where_is_cube.png
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import scene_overlap as so

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "scene_checks"
OUT.mkdir(exist_ok=True)

SX, SY = 13.0, 8.0      # px/cm（粗估）
TARGETS = [(159, 116), (225, 144), (324, 144),
           (159, 200), (225, 200), (291, 200),
           (159, 256), (225, 256), (291, 256)]
TOL = 18                # 圈内判定半径 px（约 1.4 cm）


def draw_marker(vis, x, y, idx, color=(0, 0, 255), r=17, filled=False):
    if filled:
        cv2.circle(vis, (x, y), r, color, -1, cv2.LINE_AA)
    else:
        cv2.circle(vis, (x, y), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (x, y), r, color, 3, cv2.LINE_AA)
    t = str(idx)
    (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    col = (255, 255, 255) if filled else color
    cv2.putText(vis, t, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.75, col, 2, cv2.LINE_AA)


def one_shot():
    img = so.grab_live("/dev/so101_overhead")
    if img is None:
        print("!! 打不开 /dev/so101_overhead")
        return
    mask, c, area, bbox = so.cube_info(img)
    vis = img.copy()
    if c is None:
        print("!! 没看到橙色方块（是不是被手挡住/移到画面外了）")
        for k, (x, y) in enumerate(TARGETS, 1):
            draw_marker(vis, x, y, k)
        cv2.imwrite(str(OUT / "where_is_cube.png"), vis)
        return

    cx, cy = float(c[0]), float(c[1])
    d = [np.hypot(cx - x, cy - y) for (x, y) in TARGETS]
    k = int(np.argmin(d)) + 1
    dx, dy = cx - TARGETS[k - 1][0], cy - TARGETS[k - 1][1]
    inside = d[k - 1] <= TOL

    for i, (x, y) in enumerate(TARGETS, 1):
        draw_marker(vis, x, y, i, filled=(i == k))
    cv2.circle(vis, (int(cx), int(cy)), 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(vis, (int(cx), int(cy)), TOL, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"cube=({cx:.0f},{cy:.0f})  nearest #{k}  d={d[k-1]:.0f}px",
                (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, f"cube=({cx:.0f},{cy:.0f})  nearest #{k}  d={d[k-1]:.0f}px",
                (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "where_is_cube.png"), vis)

    if inside:
        print(f"✅ 已在 #{k} 圈内  (偏差 {d[k-1]:.0f}px)")
    else:
        lr = "右" if -dx > 0 else "左"
        fb = "近" if -dy > 0 else "远"
        print(f"移到 #{k}: 往{lr}挪 {abs(dx)/SX:.1f}cm，往{fb}挪 {abs(dy)/SY:.1f}cm"
              f"   (还差 {d[k-1]:.0f}px)")
    print(f"   方块中心 ({cx:.0f},{cy:.0f}) -> {OUT/'where_is_cube.png'}")


def main():
    if "--watch" in sys.argv:
        print("每秒拍一张，Ctrl-C 退出。")
        try:
            while True:
                one_shot()
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\n[stop]")
    else:
        one_shot()


if __name__ == "__main__":
    main()
