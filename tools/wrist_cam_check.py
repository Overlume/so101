#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""腕部相机换机核查：在同一「关节位姿」下比对新相机画面与训练数据。

背景：腕部视角强依赖机械臂位姿，直接拿「第 0 帧中位图」比会误判。
做法：读到当前 6 关节角 -> 在数据集全部帧里找位姿最近的 K 帧
      -> 抽这几帧的腕部图取中位图 -> 与现场画面比 SSIM/mad/边缘IoU/颜色相关。
      另外给出两个校准量：
        * 自比基线：把 K 帧劈成两半各取中位图互比 = 同位姿下的噪声地板；
        * 几何差：相位相关 + ECC 仿射，估平移/旋转/缩放。
用法:
    python tools/wrist_cam_check.py                     # 用 /dev/so101_wrist
    python tools/wrist_cam_check.py --k 30 --dev /dev/so101_wrist
    python tools/wrist_cam_check.py --live-png old.png  # 不碰相机，用已有图片
输出:
    scene_checks/wrist_cam_check.png（三联图）
    scene_checks/wrist_cam_check_ref.png / _live.png（原图，便于人工看）
"""
import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import scene_overlap as so

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v3")
OUT = Path("./scene_checks")


def read_live_pose():
    from infer_act import build_robot
    from robust_io import read_pose_bus
    robot = build_robot(30.0)
    for attempt in range(1, 4):
        try:
            robot.connect()
            break
        except Exception as exc:
            print(f"[connect] {attempt}: {type(exc).__name__}: {exc}", flush=True)
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception:
                pass
            if attempt == 3:
                raise SystemExit("读不到机械臂位姿，先确认 /dev/so101_follower")
    names = list(robot.action_features)
    pose = read_pose_bus(robot, names)
    try:
        robot.disconnect()
    except Exception:
        pass
    return names, np.asarray(pose, dtype=np.float64)


def label_text(img, text, y=26, scale=0.62, color=(0, 255, 255)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], y + 8), (0, 0, 0), -1)
    cv2.putText(out, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
    return out


def geom_diff(ref, live):
    """相位相关估平移 + ECC 仿射估旋转/缩放。返回 dict（失败项为 None）。"""
    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY).astype(np.float32)
    res = {"shift": None, "resp": None, "rot": None, "scale": None}
    try:
        win = cv2.createHanningWindow((g1.shape[1], g1.shape[0]), cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(g1, g2, win)
        res["shift"] = (dx, dy)
        res["resp"] = resp
    except Exception:
        pass
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
        _, warp = cv2.findTransformECC(g1, g2, warp, cv2.MOTION_AFFINE, crit, None, 5)
        a, b = float(warp[0, 0]), float(warp[0, 1])
        c, d = float(warp[1, 0]), float(warp[1, 1])
        res["scale"] = float(np.sqrt(abs(a * d - b * c)))
        res["rot"] = float(np.degrees(np.arctan2(c - b, a + d)))
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/so101_wrist")
    ap.add_argument("--k", type=int, default=20, help="找多少个位姿最近的训练帧")
    ap.add_argument("--live-png", default=None, help="用图片代替现场拍摄（不连臂）")
    ap.add_argument("--dataset-root", default=str(ROOT))
    ap.add_argument("--out", default=str(OUT / "wrist_cam_check.png"))
    args = ap.parse_args()

    root = Path(args.dataset_root)
    cache = Path(tempfile.gettempdir()) / "wrist_check_cache"
    cache.mkdir(parents=True, exist_ok=True)

    # ---- 现场画面 ----
    if args.live_png:
        live = cv2.imread(args.live_png)
        if live is None:
            raise SystemExit(f"读不到图片：{args.live_png}")
        live_tag = Path(args.live_png).name
    else:
        live = so.grab_live(args.dev)
        if live is None:
            raise SystemExit(f"打不开相机 {args.dev}（是不是被别的进程占着？）")
        live_tag = "live"

    # ---- 数据集状态 ----
    print(f"数据集: {root}", flush=True)
    df = pd.read_parquet(root / "data" / "chunk-000" / "file-000.parquet",
                         columns=["episode_index", "frame_index", "observation.state"])
    states = np.asarray(df["observation.state"].tolist(), dtype=np.float64)
    print(f"  帧数 {len(states)}  关节维数 {states.shape[1]}", flush=True)

    eps = so.load_episodes(root)

    if args.live_png:
        print("  !! 没有关节位姿，退化用各集第 0 帧（起始位姿）当中位图基准", flush=True)
        sub = df[df["frame_index"] == 0].head(args.k)
    else:
        names, pose = read_live_pose()
        print("  当前关节角: " + " ".join(f"{n}={v:.1f}" for n, v in zip(names, pose)),
              flush=True)
        d = np.linalg.norm(states - pose[:states.shape[1]], axis=1)
        order = np.argsort(d)[: args.k]
        sub = df.iloc[order]
        dmin = float(d[order[0]])
        print(f"  位姿最近的 {args.k} 帧：最近距离 {dmin:.1f}°（6 维欧氏）", flush=True)
        if dmin > 30:
            print(f"  !! 最近也有 {dmin:.1f}°，当前位姿不在训练分布内，比对参考价值下降",
                  flush=True)

    # ---- 抽帧 ----
    imgs = []
    for _, r in sub.iterrows():
        ep_idx = int(r["episode_index"])
        ep = eps[eps["episode_index"] == ep_idx].iloc[0]
        fr = int(r["frame_index"])
        try:
            imgs.append(so.dataset_frame(root, ep, "wrist", fr, cache))
        except Exception as exc:
            print(f"  跳过 ep{ep_idx}f{fr}: {type(exc).__name__}: {exc}", flush=True)
    if not imgs:
        raise SystemExit("一帧训练图都没取到")
    print(f"  取到 {len(imgs)} 帧训练腕部图", flush=True)
    ref = np.median(np.stack(imgs), axis=0).astype(np.uint8)

    # ---- 自比基线（噪声地板） ----
    if len(imgs) >= 6:
        half = len(imgs) // 2
        a = np.median(np.stack(imgs[:half]), axis=0).astype(np.uint8)
        b = np.median(np.stack(imgs[half:]), axis=0).astype(np.uint8)
        print(f"  自比基线（{half} 帧 vs {len(imgs)-half} 帧，同位姿噪声地板）: "
              f"SSIM {so.ssim(a, b):.3f}  mad {so.mad(a, b):.3f}  "
              f"颜色相关 {so.hsv_corr(a, b):.3f}", flush=True)

    # ---- 指标 ----
    m_mad = so.mad(ref, live)
    m_ov = so.overlap_ratio(ref, live)
    m_ss = so.ssim(ref, live)
    m_ei = so.edge_iou(ref, live)
    m_hc = so.hsv_corr(ref, live)
    br_ref, br_live = so.brightness(ref), so.brightness(live)
    print("")
    print("现场 vs 同位姿训练中位图:")
    print(f"  mean|diff| {m_mad:.3f}   重叠率(<=25/255) {m_ov:.1%}   SSIM {m_ss:.3f}")
    print(f"  边缘 IoU {m_ei:.3f}   颜色直方图相关 {m_hc:.3f}   亮度 {br_live:.1f} "
          f"({br_live - br_ref:+.1f})")
    for i, ch in enumerate(["B", "G", "R"]):
        print(f"    {ch}: 训练 {ref[:, :, i].mean():6.1f}   现场 {live[:, :, i].mean():6.1f}"
              f"   差 {live[:, :, i].mean() - ref[:, :, i].mean():+6.1f}")

    g = geom_diff(ref, live)
    if g["shift"]:
        print(f"  几何: 平移 dx={g['shift'][0]:+.1f} dy={g['shift'][1]:+.1f} px "
              f"(响应 {g['resp']:.2f})", end="")
    if g["rot"] is not None:
        print(f"   旋转 {g['rot']:+.1f}°   缩放 {g['scale']:.3f}", flush=True)
    else:
        print("   （ECC 未收敛，几何差未估出）", flush=True)

    verdict = ("一致" if (m_ss >= 0.90 and m_hc >= 0.90 and abs(br_live - br_ref) < 20)
               else "有差异" if m_ss >= 0.75 else "差异明显")
    print(f"  判定: {verdict}", flush=True)

    # ---- 存图 ----
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out.with_name(out.stem + "_ref.png")), ref)
    cv2.imwrite(str(out.with_name(out.stem + "_live.png")), live)
    diff = cv2.applyColorMap(cv2.convertScaleAbs(cv2.absdiff(ref, live) * 3),
                             cv2.COLORMAP_JET)
    a = label_text(ref, f"train (pose-matched median, k={len(imgs)})")
    b = label_text(live, f"{live_tag}  SSIM {m_ss:.3f}")
    c = label_text(diff, f"diff x3  mad {m_mad:.3f}")
    fig = np.hstack([a, b, c])
    cv2.imwrite(str(out), fig)
    print(f"  对比图: {out}", flush=True)
    print(f"  原图: {out.with_name(out.stem + '_ref.png')} / "
          f"{out.with_name(out.stem + '_live.png')}", flush=True)


if __name__ == "__main__":
    main()
