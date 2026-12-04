#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
"""量出「方块现在在哪」和「数据集这一帧里方块在哪」的差距（像素 + 厘米）。

为什么需要它
------------
回放/推理时"抓取点偏了"有两种：

  - 臂的问题：关节轨迹没跟上  -> 用 replay_diff.py 的逐关节数字排除
  - 物体的问题：方块不在那一集的位置  -> 就是本脚本

做法：拿数据集某一集的某一帧做参考图，把现场图做**刚性配准**（平移+旋转，
只看桌面纹理、避开机械臂），再把两张图里的橙色方块中心比出来。
配准残差本身也告诉你"相机有没有被碰过"。

用法
----
    python cube_offset.py                          # 第 0 集第 0 帧 vs 现场
    python cube_offset.py --episode 0 --frame 179  # 对准抓取那一帧
    python cube_offset.py --frame 256 --save-dir /tmp/x
"""

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scene_overlap import (cube_info, dataset_frame, grab_live, load_episodes, mad,
                           overlap_ratio, ssim)

CUBE_CM = 3.0


def rigid_align(ref, mov):
    """求把 mov 对齐到 ref 的刚性变换（只用下半幅桌面纹理）。"""
    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g2 = cv2.cvtColor(mov, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = g1.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    mask[int(0.45 * h):, :] = 1
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    cc, warp = cv2.findTransformECC(g1, g2, warp, cv2.MOTION_EUCLIDEAN, crit, mask, 5)
    # findTransformECC 给出的是 ref -> mov；求逆才是 mov -> ref
    inv = cv2.invertAffineTransform(warp)
    return inv, cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root",
                    default="/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame", type=int, default=0,
                    help="参考帧号；抓取时刻可以用 --grasp 自动取")
    ap.add_argument("--grasp", action="store_true", help="用该集的抓取帧做参考")
    ap.add_argument("--dev", default="/dev/so101_overhead")
    ap.add_argument("--live-png", default=None, help="用已有照片代替现场拍")
    ap.add_argument("--save-dir",
                    default="./scene_checks")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.gettempdir()) / "scene_overlap_cache"
    cache.mkdir(parents=True, exist_ok=True)

    eps = load_episodes(root)
    row = eps[eps["episode_index"] == args.episode]
    if row.empty:
        raise SystemExit(f"没有第 {args.episode} 集")
    ep = row.iloc[0]

    frame_idx = args.frame
    if args.grasp:
        try:
            import json
            ph = json.load(open("/tmp/phase_check.json"))
            frame_idx = [o for o in ph if o["ep"] == args.episode][0]["grasp"]
            print(f"用第 {args.episode} 集的抓取帧: {frame_idx}")
        except Exception as exc:
            print(f"取抓取帧失败（{exc}），退回 --frame {frame_idx}")

    ref = dataset_frame(root, ep, "overhead", frame_idx, cache)
    if args.live_png:
        live = cv2.imread(args.live_png)
        if live is None:
            raise SystemExit(f"读不到 {args.live_png}")
    else:
        live = grab_live(args.dev)
    if live is None:
        raise SystemExit("取不到现场画面")
    h, w = ref.shape[:2]
    if live.shape[:2] != (h, w):
        live = cv2.resize(live, (w, h))

    warp, cc = rigid_align(ref, live)
    live_al = cv2.warpAffine(live, warp, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    dx, dy = float(warp[0, 2]), float(warp[1, 2])
    deg = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))

    m1, c1, a1, b1 = cube_info(ref)
    m2, c2, a2, b2 = cube_info(live_al)

    scale = None
    if a1:
        side = float(np.sqrt(a1))
        scale = CUBE_CM / side          # cm/px

    print(f"\n参考: ep{args.episode} 第 {frame_idx} 帧   ({root.name})")
    print(f"刚性配准: dx={dx:+.1f}px dy={dy:+.1f}px 旋转={deg:+.2f}°  ECC={cc:.3f}")
    if abs(dx) < 3 and abs(dy) < 3 and abs(deg) < 0.3:
        print("  -> 相机/桌面没有移动")
    else:
        print("  -> 相机或桌面被动过，下面的方块位移已经扣掉了这部分")

    if not c1:
        print("参考帧里没找到方块（被机械臂挡住了？换一帧试试）")
    elif not c2:
        print("现场画面里没找到方块")
    else:
        ddx, ddy = c2[0] - c1[0], c2[1] - c1[1]
        dist = float(np.hypot(ddx, ddy))
        print(f"\n方块中心  参考 ({c1[0]:.1f}, {c1[1]:.1f})   现场 ({c2[0]:.1f}, {c2[1]:.1f})")
        print(f"  位移 dx={ddx:+.1f}px dy={ddy:+.1f}px  直线 {dist:.1f}px", end="")
        if scale:
            print(f"  ≈ {dist * scale:.1f} cm   (1 px ≈ {scale * 10:.2f} mm，按方块 3 cm 估)")
        else:
            print()
        if scale:
            cm = dist * scale
            if cm < 0.8:
                print("  判定: 方块位置和这一帧几乎一致")
            elif cm < 2.0:
                print("  判定: 偏了不到一个方块，抓取会边缘化")
            else:
                print("  判定: 明显不在这一帧的位置，回放/推理必然抓不到")

    # 对照图
    vis = ref.copy()
    if c1:
        cv2.circle(vis, (int(c1[0]), int(c1[1])), 6, (0, 255, 0), 2)
    vis2 = live_al.copy()
    if c2:
        cv2.circle(vis2, (int(c2[0]), int(c2[1])), 6, (0, 0, 255), 2)
    d = cv2.absdiff(ref, live_al)
    heat = cv2.applyColorMap(cv2.convertScaleAbs(d, alpha=6), cv2.COLORMAP_JET)
    panel = np.hstack([vis, vis2, heat])
    txt = (f"ep{args.episode} f{frame_idx} | live(aligned) | diff    "
           f"cube dx={ddx:+.0f} dy={ddy:+.0f}px" if c1 and c2 else "cube not found")
    cv2.putText(panel, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    out = save_dir / f"cube_offset_ep{args.episode}_f{frame_idx}.png"
    cv2.imwrite(str(out), panel)

    print(f"\n整体相似度: mean|diff| {mad(ref, live_al):.3f}  "
          f"重叠率 {overlap_ratio(ref, live_al):.1%}  SSIM {ssim(ref, live_al):.3f}")
    print(f"对照图: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
