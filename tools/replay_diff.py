#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""
replay_diff.py —— 定位 "lerobot-replay 复现出来的动作和数据集不一致" 的原因。

原理
----
数据集里存的是**相对录制时那份校准**的关节量:
  * 机身 5 关节(DEGREES): deg = (raw - (range_min+range_max)/2) * 360/4095
  * 夹爪(RANGE_0_100):   pct = (raw - range_min) / (range_max - range_min) * 100
`lerobot-replay` 只做一件事:用**当前**加载的 calibration 文件把 action 反算成
Goal_Position 再发出去(motors_bus._unnormalize)。数据集里没有绝对位置,所以一旦
replay 用的校准 != 录制时的校准,整条轨迹就会整体平移。

本脚本把 replay 的回放循环照抄一遍,同时读回从臂实际位置,和数据集里的
observation.state 逐帧对比:

  * 每个关节 mean(got-ds) 是明显非零常数 -> 校准(mid)不一致
  * mean(got-ds) ≈ 0 但 std/max 大      -> 跟踪/动力学差异(PID、下垂、滞后)
  * 两者都很小                          -> replay 其实是准的,问题在场景/相机/episode

用法
----
  python replay_diff.py --episode 0 --offline      # 不连硬件,只看换算表
  python replay_diff.py --episode 0 --duration 5   # 真机先跑 5 秒
  python replay_diff.py --episode 0                # 跑完整一集

输出 replay_diff_ep{N}.csv 和终端里的逐关节统计表(deg / 夹爪 0-100)。
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

RES = 4095  # sts3215 12bit

DEFAULT_ROOT = "/home/overlume/so101/so101-act-real/datasets/grab-orange-cube-v1"
DEFAULT_REPO = "overlume/grab-orange-cube-v1"
DEFAULT_CALIB = (
    "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower/so_follower.json"
)


def raw_of(name, val, calib):
    """数据集里的归一化值 -> 原始编码器值(等价于 _unnormalize)。"""
    lo = float(calib[name]["range_min"])
    hi = float(calib[name]["range_max"])
    if name == "gripper":
        return lo + val / 100.0 * (hi - lo)
    return val * RES / 360.0 + (lo + hi) / 2.0


def load_episode(root, episode):
    """直接读 parquet,避免逐帧解码两路视频拖慢 30Hz 循环。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("overlume/grab-orange-cube-v1", root=root)  # 只为拿 meta
    names = [str(n) for n in ds.meta.features["action"]["names"]]
    try:
        start = int(ds.meta.episodes[episode]["dataset_from_index"])
        stop = int(ds.meta.episodes[episode]["dataset_to_index"])
    except AttributeError:
        start = int(ds.episode_data_index["from"][episode])
        stop = int(ds.episode_data_index["to"][episode])
    fps = float(ds.meta.fps)

    files = sorted((Path(root) / "data").rglob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    df = df.sort_values("index").reset_index(drop=True)
    acts = np.stack(df["action"].values)[start:stop].astype(float)
    states = np.stack(df["observation.state"].values)[start:stop].astype(float)
    return names, start, stop, fps, acts, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--repo_id", default=DEFAULT_REPO)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--calib", default=DEFAULT_CALIB)
    ap.add_argument("--port", default="/dev/so101_follower")
    ap.add_argument("--id", default="so_follower")
    ap.add_argument("--duration", type=float, default=None, help="只回放前 N 秒")
    ap.add_argument("--offline", action="store_true", help="不连硬件,只打印换算表")
    args = ap.parse_args()

    names, start, stop, fps, acts, states = load_episode(args.root, args.episode)
    short = [n.removesuffix(".pos") for n in names]
    calib = json.loads(Path(args.calib).read_text())

    n_total = stop - start
    print(f"episode {args.episode}: {n_total} frames  ({n_total / fps:.1f}s @ {fps:g}fps)")
    print(f"calibration: {args.calib}")
    print(
        "frame0 action -> raw:",
        {s: round(raw_of(s, v, calib), 1) for s, v in zip(short, acts[0])},
    )
    print()

    if args.offline:
        for s in short:
            lo, hi = calib[s]["range_min"], calib[s]["range_max"]
            print(f"  {s:14s} range {lo:5.0f}..{hi:5.0f}  mid {(lo + hi) / 2:7.1f}")
        return

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    cfg = SO101FollowerConfig(port=args.port, id=args.id, calibration_dir=Path(args.calib).parent)
    robot = SO101Follower(cfg)
    robot.connect()
    print("起始位姿:", {k: round(float(v), 2) for k, v in robot.get_observation().items()})
    print("3 秒后开始回放, 现在请把手拿开...")
    time.sleep(3)

    n = n_total if args.duration is None else min(n_total, int(args.duration * fps))
    rows = []
    t0 = time.perf_counter()
    try:
        for k in range(n):
            action = {name: float(v) for name, v in zip(names, acts[k])}
            sent = robot.send_action(action)
            obs = robot.get_observation()
            got = [float(obs[f"{s}.pos"]) for s in short]
            rows.append([k] + list(acts[k]) + list(states[k]) + got)
            if k % int(fps * 2) == 0:
                print(f"  frame {k}/{n}", flush=True)
            # 按数据集节拍(与 lerobot-replay 一致)
            lag = k / fps - (time.perf_counter() - t0)
            if lag > 0:
                time.sleep(lag)
    except KeyboardInterrupt:
        print("\n中断, 用已采集的帧统计")
    finally:
        robot.disconnect()

    out = Path(f"replay_diff_ep{args.episode}.csv")
    header = (
        ["frame"]
        + [f"action_{s}" for s in short]
        + [f"ds_state_{s}" for s in short]
        + [f"got_{s}" for s in short]
    )
    with out.open("w", newline="") as f:
        csv.writer(f).writerows([header] + rows)

    arr = np.array([r[1:] for r in rows], dtype=float)
    m = len(short)
    target, ds_state, got = arr[:, :m], arr[:, m : 2 * m], arr[:, 2 * m : 3 * m]

    print()
    print(f"wrote {out}  ({len(rows)} frames)")
    print()
    print("逐关节统计 (deg, gripper 为 0-100)")
    print(f"{'joint':14s}{'mean(got-ds)':>14s}{'std':>8s}{'max|diff|':>11s}{'mean(act-ds)':>14s}")
    for i, s in enumerate(short):
        d = got[:, i] - ds_state[:, i]
        print(f"{s:14s}{d.mean():+14.2f}{d.std():8.2f}{np.abs(d).max():11.2f}{(target[:, i] - ds_state[:, i]).mean():+14.2f}")
    print()
    print("判读:")
    print("  mean(got-ds) 各关节都是同量级的非零常数 -> 校准 mid 与录制时不同(整体平移)")
    print("  mean(got-ds) ≈ 0 但 std/max 大        -> 跟踪/动力学差异")
    print("  两者都很小                            -> replay 是准的, 偏差来自场景/相机/episode")


if __name__ == "__main__":
    main()