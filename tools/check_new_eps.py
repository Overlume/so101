import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
# -*- coding: utf-8 -*-
"""检查新增 episode 的方块起点是否落在 9 个目标点上。"""
import json
import sys

import numpy as np

TGT = [(159, 116), (225, 144), (324, 144),
       (159, 200), (225, 200), (291, 200),
       (159, 256), (225, 256), (291, 256)]

START_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 101
END_EP = int(sys.argv[2]) if len(sys.argv) > 2 else 119


def main():
    recs = {r["ep"]: r for r in json.load(open("scene_checks/cube_start_scan.json"))}
    print("%4s %16s %6s %8s" % ("ep", "cube x,y", "最近点", "偏差"))
    hit = {}
    for e in range(START_EP, END_EP):
        r = recs.get(e)
        if not r or np.isnan(r["x"]):
            print("%4d   未检出" % e)
            continue
        d = [np.hypot(r["x"] - x, r["y"] - y) for x, y in TGT]
        k = int(np.argmin(d)) + 1
        print("%4d (%6.1f,%6.1f)   #%d  %6.1fpx" % (e, r["x"], r["y"], k, d[k - 1]))
        if d[k - 1] <= 25:
            hit[k] = hit.get(k, 0) + 1
    print("\n各点命中(<=25px):", {k: hit.get(k, 0) for k in range(1, 10)})
    print("未覆盖:", [k for k in range(1, 10) if hit.get(k, 0) == 0])


if __name__ == "__main__":
    main()
