#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""汇总 eval_bench 的 trials.csv：区分「首次成功率」和「重试后成功率」。

用法:
    python retry_stat.py                        # 用最新的 eval_results 目录
    python retry_stat.py eval_results/20261101_170256
"""
import csv
import sys
from pathlib import Path

HERE = Path("./")


def latest_dir():
    ds = sorted((HERE / "eval_results").glob("2*"))
    if not ds:
        raise SystemExit("找不到 eval_results/*")
    return ds[-1]


def wilson(k, n):
    """二项比例的 95% 置信区间（Wilson）。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else latest_dir()
    f = d / "trials.csv"
    if not f.exists():
        raise SystemExit(f"没有 {f}")
    rows = list(csv.DictReader(open(f)))
    if not rows:
        raise SystemExit("trials.csv 是空的")

    def num(r, k, dv=0.0):
        try:
            return float(r.get(k) or dv)
        except ValueError:
            return dv

    print(f"目录: {d.name}   试验数: {len(rows)}")
    has_att = "attempts" in rows[0]
    if not has_att:
        print("(没有 attempts 列：这些数据是加 --auto_retry 之前跑的)")

    ok_all = [r for r in rows if r["verdict"] == "SUCCESS"]
    first = [r for r in rows if r["verdict"] == "SUCCESS"
             and (not has_att or num(r, "attempts", 1) == 1)]
    retried = [r for r in rows if has_att and num(r, "attempts", 1) > 1]

    def show(tag, k, n):
        lo, hi = wilson(k, n)
        print(f"  {tag:16s} {k:3d}/{n:<3d} = {100.0*k/max(n,1):5.1f}%   "
              f"95% CI [{100*lo:.0f}%, {100*hi:.0f}%]")

    print("\n总体：")
    show("重试后成功", len(ok_all), len(rows))
    show("首次尝试成功", len(first), len(rows))
    if has_att:
        print(f"  需要重试的试验      {len(retried)}/{len(rows)} "
              f"({100.0*len(retried)/len(rows):.0f}%)")

    print("\n分起点（重试后 / 首次）：")
    starts = []
    for r in rows:
        if r.get("start_x") and r.get("start_y"):
            starts.append((num(r, "start_x"), num(r, "start_y")))
    names = {}
    seen = []
    for sx, sy in starts:
        if not seen:
            seen.append((sx, sy))
            continue
        if all(abs(sx - a) > 60 or abs(sy - b) > 60 for a, b in seen):
            seen.append((sx, sy))
    for i, (sx, sy) in enumerate(seen, 1):
        grp = [r for r in rows if r.get("start_x") and
               abs(num(r, "start_x") - sx) <= 60 and abs(num(r, "start_y") - sy) <= 60]
        k = sum(1 for r in grp if r["verdict"] == "SUCCESS")
        k1 = sum(1 for r in grp if r["verdict"] == "SUCCESS"
                 and (not has_att or num(r, "attempts", 1) == 1))
        names[f"S{i}"] = (sx, sy)
        print(f"  S{i}({sx:.0f},{sy:.0f})  {k}/{len(grp)}  首次 {k1}/{len(grp)}")

    okpx = [num(r, "moved_px") for r in ok_all]
    fail = [r for r in rows if r["verdict"] != "SUCCESS"]
    if okpx:
        print(f"\n成功时方块位移: 中位 {sorted(okpx)[len(okpx)//2]:.0f}px  "
              f"范围 {min(okpx):.0f}–{max(okpx):.0f}px")
    if fail:
        fm = [num(r, "moved_px") for r in fail]
        print(f"失败时方块位移: 中位 {sorted(fm)[len(fm)//2]:.0f}px  "
              f"范围 {min(fm):.0f}–{max(fm):.0f}px")
    print("\n注：n<30 时单个起点的成功率 95% 区间宽达 ±30%，"
          "点与点之间的差异基本无法区分；只看总体。")


main()
