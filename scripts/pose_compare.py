#!/usr/bin/env python3
"""把「机械臂当前位姿」和「数据集里的机械臂位姿」逐关节对比。

为什么需要它
------------
抓取点突然偏了，有两种完全不同的原因，处理方法相反：

  A. 标定/指令层的问题  —— 关节读数本身就变了
  B. 机械层的问题        —— 舵机输出轴和打印件之间打滑（"舵盘跳齿"）、
                            夹爪手指被掰变形

    注意 B 的坑：舵机编码器在舵机内部。打滑发生在「舵机输出轴 ↔ 3D 打印连杆」
    之间时，舵机自己仍然认为位置是对的 —— **关节读数看起来完全正常**，
    但机械臂实际姿态已经偏了。所以光比关节数字永远查不出 B。

本脚本两件事一起做：
  1) --live        读当前关节角，和数据集各阶段位姿逐关节比（查 A）
  2) --park PHASE  把臂开到数据集的平均位姿，再拍一张图和数据集同相位画面比（查 B）
      关节读数吻合、但图像对不上  -> 机械打滑
      关节读数就不吻合            -> 标定/指令问题
      两者都吻合                  -> 机械正常，偏移来自场景/物体位置

数据集各阶段（自动识别，不靠人工标注）：
    start  第 0 帧
    grasp  夹爪第一次合上的那一帧（夹持接触点）
    place  夹爪第一次重新张开的那一帧（放下瞬间）
    end    最后一帧

用法
----
    python pose_compare.py                        # 只打印数据集各阶段位姿
    python pose_compare.py --live                 # 加上当前实际位姿的差值
    python pose_compare.py --live --park start    # 先归到数据集起始位姿再比
    python pose_compare.py --park grasp --snap    # 归到抓取位姿并拍图对照
    python pose_compare.py --samples 30           # 用多少集统计
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

PHASES = ("start", "grasp", "place", "end")


# ---------------------------------------------------------------- 数据集

def load_data(root: Path) -> pd.DataFrame:
    files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"找不到 data parquet：{root}/data")
    cols = ["episode_index", "frame_index", "observation.state", "action"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def episode_phases(sts: np.ndarray):
    """从夹爪轨迹认出 夹持 / 放下 两个时刻（已在全部 101 集上验证：99 集检出）。

    这批示范的夹爪序列是：起始闭合 -> 张开接近 -> 合上把方块夹住（卡在方块宽度，
    比最大张开小很多）-> 抬起搬运 -> 张开放下 -> 收回闭合。所以：
        i_open1  第一次张开超过 55% 量程的位置
        之后第一段持续下降 = 合上夹爪
        速度归零且仍在半开以上 = 夹稳方块的时刻  -> grasp
        之后再次张开超过 55% = 放下瞬间          -> place
    """
    g = sts[:, 5].astype(float)
    n = len(g)
    if n < 60:
        return None
    k = 7
    gs = np.convolve(g, np.ones(k) / k, mode="same")
    lo, hi = np.percentile(gs, [2, 98])
    if hi - lo < 10:
        return None
    thr_hi = lo + 0.55 * (hi - lo)
    thr_lo = lo + 0.15 * (hi - lo)

    i_open1 = None
    for i in range(5, n):
        if gs[i] > thr_hi:
            i_open1 = i
            break
    if i_open1 is None or i_open1 > 0.6 * n:
        return None

    d = np.diff(gs)
    i_fall = None
    run = 0
    for i in range(i_open1 + 3, n - 8):
        run = run + 1 if d[i] < -0.12 else 0
        if run >= 5:
            i_fall = i - 4
            break
    if i_fall is None:
        return None

    i_grasp = None
    for i in range(i_fall + 3, n - 6):
        if abs(d[i]) < 0.10 and gs[i] > thr_lo:
            i_grasp = i
            break
    if i_grasp is None:
        return None

    i_open2 = None
    for i in range(i_grasp + 8, n):
        if gs[i] > thr_hi:
            i_open2 = i
            break
    if i_open2 is None:
        return None

    return {"start": 0, "grasp": i_grasp, "place": i_open2, "end": n - 1}


def collect(root: Path, samples: int, episode_list):
    eps_meta = None
    data = load_data(root)
    groups = {int(k): v for k, v in data.groupby("episode_index", sort=True)}
    idx = sorted(groups)
    if episode_list:
        idx = [i for i in idx if i in episode_list]
    elif samples < len(idx):
        pick = np.linspace(0, len(idx) - 1, samples).round().astype(int)
        idx = [idx[i] for i in sorted(set(pick.tolist()))]

    poses = {p: [] for p in PHASES}
    used, skipped = [], []
    per_ep = {}
    for e in idx:
        sts = np.stack(groups[e]["observation.state"].to_list())
        ph = episode_phases(sts)
        if ph is None:
            skipped.append(e)
            continue
        for p in PHASES:
            poses[p].append(sts[ph[p]])
        per_ep[e] = {p: sts[ph[p]] for p in PHASES}
        used.append({"episode": e, **{p: int(ph[p]) for p in PHASES}})

    if not used:
        raise SystemExit("没有可用的集（夹爪没检测到开合动作）")

    stats = {}
    for p in PHASES:
        arr = np.stack(poses[p])            # (n, 6)
        stats[p] = {"mean": arr.mean(axis=0), "std": arr.std(axis=0), "n": len(arr)}
    return stats, used, skipped, data, per_ep


# ---------------------------------------------------------------- 机械臂

def open_arm(port, robot_id, calib):
    from pathlib import Path as P
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    robot = SO101Follower(SO101FollowerConfig(
        port=port, id=robot_id, calibration_dir=P(calib), cameras={}))
    robot.connect()
    return robot


def read_live(robot, names):
    from robust_io import read_pose_bus
    return read_pose_bus(robot, names)


def go_to(robot, names, target, seconds=3.0, hz=60.0):
    from robust_io import read_pose_bus, send_goal
    import time
    cur = read_pose_bus(robot, names)
    n = max(1, int(seconds * hz))
    for i in range(1, n + 1):
        p = cur + (np.asarray(target, dtype=np.float32) - cur) * (i / n)
        send_goal(robot, {names[j]: float(p[j]) for j in range(len(names))})
        time.sleep(1.0 / hz)
    time.sleep(0.6)
    return read_pose_bus(robot, names)


# ---------------------------------------------------------------- 展示

def table(stats):
    print(f"\n数据集各阶段位姿（{stats['start']['n']} 集，单位度）")
    head = f"{'joint':<14}" + "".join(f"{p:>22}" for p in PHASES)
    print(head)
    print("-" * len(head))
    for j, name in enumerate(JOINTS):
        row = f"{name:<14}"
        for p in PHASES:
            m, s = stats[p]["mean"][j], stats[p]["std"][j]
            row += f"{m:>13.1f} ±{s:>6.1f}"
        print(row)


def delta_block(stats, live, tag):
    print(f"\n{tag}")
    print(f"{'joint':<14}{'数据集 start':>14}{'当前':>10}{'差值':>10}{'σ':>9}{'':>6}")
    print("-" * 64)
    worst = (0.0, "")
    for j, name in enumerate(JOINTS):
        m = stats["start"]["mean"][j]
        s = max(stats["start"]["std"][j], 0.5)
        d = live[j] - m
        z = abs(d) / s
        flag = ""
        if z >= 3.0:
            flag = "  <== 偏离显著"
        elif z >= 2.0:
            flag = "  (偏)"
        print(f"{name:<14}{m:>14.1f}{live[j]:>10.1f}{d:>+10.1f}{z:>9.2f}{flag}")
        if z > worst[0]:
            worst = (z, name)
    print("-" * 64)
    print(f"最大偏离: {worst[1]} ({worst[0]:.2f}σ)")
    return worst


def snap_compare(root, phase, phase_frames, save_dir):
    """拍一张 overhead，和数据集同相位的画面比。"""
    import cv2
    import tempfile
    from scene_overlap import dataset_frame, grab_live, mad, overlap_ratio, ssim

    cache = Path(tempfile.gettempdir()) / "scene_overlap_cache"
    cache.mkdir(parents=True, exist_ok=True)
    eps = pd.concat([pd.read_parquet(f) for f in
                     sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))],
                    ignore_index=True)
    by_ep = {int(r["episode_index"]): r for _, r in eps.iterrows()}

    refs = []
    for e, fr in phase_frames:
        if e in by_ep:
            try:
                refs.append(dataset_frame(root, by_ep[e], "overhead", fr, cache))
            except Exception as exc:
                print(f"  抽帧失败 ep{e}: {exc}")
    if not refs:
        print("  没有可用的数据集参考帧")
        return None
    h, w = refs[0].shape[:2]
    refs = [r if r.shape[:2] == (h, w) else cv2.resize(r, (w, h)) for r in refs]
    med = np.median(np.stack(refs), axis=0).astype(np.uint8)

    live = grab_live("/dev/so101_overhead")
    if live is None:
        print("  overhead 取不到画面")
        return None
    if live.shape[:2] != (h, w):
        live = cv2.resize(live, (w, h))

    # 全图刚性对齐：估计相机/桌面之间的整体位移与旋转
    # 只看桌面纹理（下半幅），避开机械臂所在的区域
    g1 = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g2 = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hh, ww = g1.shape[:2]
    mask = np.zeros((hh, ww), np.uint8)
    mask[int(0.45 * hh):, :] = 1
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
        cc, warp = cv2.findTransformECC(g1, g2, warp, cv2.MOTION_EUCLIDEAN, crit, mask, 5)
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        deg = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
        print(f"\n桌面刚性对齐（只取下半幅桌面纹理，避开机械臂）:")
        print(f"  位移 dx={dx:+.1f}px  dy={dy:+.1f}px   旋转 {deg:+.2f}°   ECC={cc:.3f}")
        print(f"  解读: |dx|,|dy| < 3px 且 |旋转| < 0.3° -> 相机/桌面没动；"
              f"再大就是相机被碰过")
    except Exception as exc:
        dx = dy = deg = None
        print(f"\n桌面刚性对齐失败: {type(exc).__name__}: {exc}")

    m = mad(med, live)
    ov = overlap_ratio(med, live)
    ss = ssim(med, live)
    print(f"\n图像对照（数据集 {phase} 相位 vs 当前，n={len(refs)}）:")
    print(f"  mean|diff| {m:.3f}   重叠率 {ov:.1%}   SSIM {ss:.3f}")
    print(f"  (参考: 数据集内部同相位波动 p90 约 0.04-0.10；{phase} 相位本身方差更大)")

    panel = np.hstack([med, live])
    cv2.putText(panel, f"dataset {phase} | live   mad={m:.3f} ssim={ss:.3f}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    out = Path(save_dir) / f"pose_check_{phase}.png"
    cv2.imwrite(str(out), panel)
    print(f"  对照图: {out}")
    return {"mad": round(m, 4), "overlap": round(ov, 4), "ssim": round(ss, 4),
            "ecc": None if dx is None else {"dx": round(dx, 2), "dy": round(dy, 2),
                                            "rot_deg": round(deg, 3)},
            "figure": str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=DEFAULT_ROOT)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--episodes", default=None, help="逗号分隔，限定统计集号")
    ap.add_argument("--port", default="/dev/so101_follower")
    ap.add_argument("--id", default="so_follower")
    ap.add_argument("--calib", default=CALIB)
    ap.add_argument("--live", action="store_true", help="读当前关节角并对比")
    ap.add_argument("--park", choices=PHASES, default=None,
                    help="把臂开到数据集该阶段的平均位姿")
    ap.add_argument("--ref-episode", type=int, default=None,
                    help="用这一集的真实位姿作为 --park 目标（比用均值更有意义）")
    ap.add_argument("--snap", action="store_true", help="伴随 --park 拍图对照")
    ap.add_argument("--save-dir",
                    default="./scene_checks")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    ep_list = [int(x) for x in args.episodes.split(",")] if args.episodes else None
    stats, used, skipped, data, per_ep = collect(root, args.samples, ep_list)
    print(f"数据集: {root}")
    print(f"参与统计 {len(used)} 集" + (f"，跳过 {len(skipped)} 集（夹爪无开合）" if skipped else ""))
    table(stats)

    print("\n各阶段帧号示例:", used[:3])

    report = {"dataset_root": str(root), "n_episodes": len(used),
              "phase_pose": {p: {"mean": [round(float(x), 2) for x in stats[p]["mean"]],
                                 "std": [round(float(x), 2) for x in stats[p]["std"]]}
                             for p in PHASES},
              "episodes": used}

    names = [f"{j}.pos" for j in JOINTS]
    robot = None
    need_arm = args.live or args.park
    if need_arm:
        try:
            robot = open_arm(args.port, args.id, args.calib)
        except Exception as exc:
            print(f"\n连不上机械臂: {type(exc).__name__}: {exc}")
            print("（如果别的程序正占着 /dev/so101_follower，先把它停掉）")
            return 2

    try:
        if robot is not None:
            live = read_live(robot, names)
            worst = delta_block(stats, live, "当前位姿 vs 数据集起始位姿")
            report["live_pose"] = [round(float(x), 2) for x in live]

            if args.park:
                if args.ref_episode is not None:
                    if args.ref_episode not in per_ep:
                        print(f"\n第 {args.ref_episode} 集没有可用相位标注")
                        return 3
                    target = per_ep[args.ref_episode][args.park]
                    print(f"\n目标 = 第 {args.ref_episode} 集的 {args.park} 位姿")
                else:
                    target = stats[args.park]["mean"]
                    print(f"\n目标 = 数据集 {args.park} 相位平均位姿")
                print("正在开过去 ...")
                got = go_to(robot, names, target)
                arr = np.abs(got - target)
                print(f"到达后与目标的残差(度): {np.round(arr, 2).tolist()}  最大 {arr.max():.2f}")
                if arr.max() > 3.0:
                    print("  残差偏大：要么被挡住，要么该关节本身有问题")
                report["park"] = {"phase": args.park,
                                  "target": [round(float(x), 2) for x in target],
                                  "reached": [round(float(x), 2) for x in got],
                                  "residual_max": round(float(arr.max()), 2)}
                if args.snap:
                    if args.ref_episode is not None:
                        frames = [(args.ref_episode,
                                   [u for u in used if u["episode"] == args.ref_episode][0][args.park])]
                    else:
                        frames = [(u["episode"], u[args.park]) for u in used[:8]]
                    r = snap_compare(root, args.park, frames, save_dir)
                    if r:
                        report["snap"] = r
    finally:
        if robot is not None:
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"断开总线失败: {exc}")

    if robot is not None:
        print("\n解读:")
        print("  关节读数就偏 -> 标定/指令层问题（A）")
        print("  关节读数吻合但 --snap 图像对不上 -> 机械打滑（B）：舵盘跳齿或夹爪变形")
        print("  两者都吻合 -> 机械正常，偏移来自场景（方块位置）或策略本身")

    rp = save_dir / "pose_compare.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告: {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
