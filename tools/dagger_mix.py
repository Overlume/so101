#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""DAgger 配比复盘：量化干预集与主示范集在帧数/动作速度/静止占比/状态覆盖上的差异。

为什么需要它
------------
act_v4 在 v3(=v2+15 集 DAgger) 上微调后，10k/15k 出现"臂几乎不动"(moved<=6px,
arm_err~175deg) 的停滞型失败。训练 loss 从 10k 到 20k 一直是 0.060-0.064，
看不出异常，所以只能从数据侧找：干预集到底贡献了什么。

结论（2026-11-05 实测，见 docs/HANDOFF.md 7.4）:
  - dagger_collect.py 只在 manual 分支 add_frame（第 336 行），策略模式不落盘，
    所以 15 集干预数据 100% 是人手接管段，没有任何 on-policy 状态。
  - 其动作速度 p95 中位数 0.94 deg/tick，只有 v2(3.09) 的 30%，静止 tick 占比高 14pp。

用法
----
  python tools/dagger_mix.py
  python tools/dagger_mix.py --dagger grab_orange_cube_dagger --main grab_orange_cube_v2
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

DATASETS = "/home/overlume/so101/so101-act-real/datasets"
JOINTS = ["pan", "lift", "elbow", "wrist_flex", "wrist_roll", "grip"]


def load(name):
    fs = sorted(glob.glob(os.path.join(DATASETS, name, "data", "chunk-*", "*.parquet")))
    if not fs:
        raise SystemExit("找不到数据集: %s" % os.path.join(DATASETS, name))
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return df


def as_mat(df, col):
    return np.stack(df[col].apply(lambda x: np.asarray(x, dtype=np.float32)).values)


def per_episode(name, df):
    A = as_mat(df, "action")
    S = as_mat(df, "observation.state")
    E = df["episode_index"].values
    rows = []
    for e in np.unique(E):
        a, s = A[E == e], S[E == e]
        if len(a) < 10:
            continue
        d = np.abs(np.diff(a, axis=0))
        v = np.diff(a, axis=0)
        sgn = np.sign(np.round(v, 2))
        mov = np.abs(v) > 0.3
        rev = 0
        for j in range(v.shape[1]):
            col = sgn[:, j][mov[:, j]]
            col = col[col != 0]
            if len(col) > 1:
                rev += int((np.diff(col) != 0).sum())
        rows.append(dict(ep=int(e), frames=len(a),
                         p95=float(np.percentile(d, 95)),
                         static=float((d.max(axis=1) < 0.5).mean()),
                         rev_per100=100.0 * rev / len(a)))
    return pd.DataFrame(rows), A, S, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dagger", default="grab_orange_cube_dagger")
    ap.add_argument("--main", default="grab_orange_cube_v2")
    ap.add_argument("--mixed", default="grab_orange_cube_v3")
    args = ap.parse_args()

    rd, Ad, Sd, Ed = per_episode(args.dagger, load(args.dagger))
    rm, Am, Sm, Em = per_episode(args.main, load(args.main))

    n_dag_frames = int(rd.frames.sum())
    n_main_frames = int(rm.frames.sum())
    print("== 规模 ==")
    print("  主示范 %-24s %3d 集 %6d 帧" % (args.main, len(rm), n_main_frames))
    print("  干预集 %-24s %3d 集 %6d 帧" % (args.dagger, len(rd), n_dag_frames))
    print("  干预占比: 集数 %.1f%% / 帧数 %.2f%%"
          % (100.0 * len(rd) / (len(rd) + len(rm)),
             100.0 * n_dag_frames / (n_dag_frames + n_main_frames)))
    try:
        mix = load(args.mixed)
        print("  合并集 %-24s %3d 集 %6d 帧" % (args.mixed,
              mix["episode_index"].nunique(), len(mix)))
    except SystemExit:
        pass

    print("\n== 逐集动作动力学 (action 差分, deg/tick) ==")
    hdr = "%-10s %6s %8s %8s %8s"
    print(hdr % ("set", "eps", "frames", "p95", "static%"))
    for lab, r in (("main", rm), ("dagger", rd)):
        print("%-10s %6d %8.0f %8.2f %8.1f%%"
              % (lab, len(r), r.frames.mean(), r.p95.median(), 100 * r.static.median()))
    print("  rev/100tick  main=%.2f  dagger=%.2f"
          % (rm.rev_per100.mean(), rd.rev_per100.mean()))

    print("\n== 干预集逐集 ==")
    print("%5s %7s %7s %8s %9s" % ("ep", "frames", "p95", "static%", "rev/100"))
    for _, row in rd.iterrows():
        print("%5d %7d %7.2f %7.1f%% %9.1f"
              % (row.ep, row.frames, row.p95, 100 * row.static, row.rev_per100))

    print("\n== 状态覆盖（干预集相对主集 1%-99% 区间）==")
    print("%-11s %9s %9s %8s %8s %8s %7s"
          % ("joint", "main_1%", "main_99%", "dag_mean", "dag_1%", "dag_99%", "out%"))
    for j, n in enumerate(JOINTS):
        lo, hi = np.percentile(Sm[:, j], [1, 99])
        out = float(((Sd[:, j] < lo) | (Sd[:, j] > hi)).mean() * 100)
        print("%-11s %9.1f %9.1f %8.1f %8.1f %8.1f %6.1f%%"
              % (n, lo, hi, Sd[:, j].mean(),
                 np.percentile(Sd[:, j], 1), np.percentile(Sd[:, j], 99), out))

    print("\n== 判读 ==")
    ratio = rm.p95.median() / max(rd.p95.median(), 1e-6)
    print("  动作速度: 干预集 p95 只有主集的 1/%.1f；静止 tick 多 %.0f 个百分点"
          % (ratio, 100 * (rd.static.median() - rm.static.median())))
    print("  => 微调时收到的是大量\"慢且静止\"的标签，与 10k/15k 的停滞型失败同向。")


if __name__ == "__main__":
    main()
