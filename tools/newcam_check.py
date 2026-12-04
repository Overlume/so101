#!/usr/bin/env python
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
# -*- coding: utf-8 -*-
"""录制完 / 合并后，快速体检一个数据集：集数、帧数、每集时长、首帧起点、腕部画面。

用法：
    PYTHONPATH=. python tools/newcam_check.py --root ../so101-act-real/datasets/grab_orange_cube_newcam
    PYTHONPATH=. python tools/newcam_check.py --root .../datasets/grab_orange_cube_v3b --save wrist_after

看什么：
  * 集数/帧数对不对（20 集、约 6~9 千帧）
  * 每集 10~20 s（300~600 帧）；<8 s 的回合多半是误按键
  * 首帧肩/肘/腕几维的散度（起点是否真的摆开了）
  * 腕部清晰度（Laplacian 方差）：老机训练集中位 52，新机实测 70
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, "/home/overlume/lerobot/src")

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def sharpen(img):
    """img: HxWx3 float 0..1 -> Laplacian 方差（与 tools/wrist_quality.py 同一口径）。"""
    g = cv2.cvtColor(np.ascontiguousarray((img * 255).astype(np.uint8)), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", default="overlume/grab_orange_cube_newcam")
    ap.add_argument("--root", required=True)
    ap.add_argument("--save", default="newcam", help="腕部样片的文件名前缀（存到 scene_checks/）")
    args = ap.parse_args()

    ds = LeRobotDataset(args.repo_id, root=args.root)
    eps = ds.meta.episodes
    n_ep = len(eps)
    print(f"repo={args.repo_id}")
    print(f"root={args.root}")
    print(f"集数 {n_ep}  帧数 {ds.num_frames}  平均 {ds.num_frames / max(n_ep, 1):.0f} 帧/集")

    lens = [int(x) for x in eps["length"]]
    print(f"时长 每集 %.1f~%.1f s（中位 %.1f）" % (min(lens) / 30, max(lens) / 30, np.median(lens) / 30))
    short = [i for i, L in enumerate(lens) if L < 240]
    if short:
        print(f"!! 偏短的集（<8 s）：{short}")

    starts, sharp = [], []
    for i in range(n_ep):
        from_i = int(eps[i]["dataset_from_index"])
        item = ds[from_i]
        st = np.asarray(item["observation.state"].numpy().ravel()[:6], dtype=np.float32)
        starts.append(st)
        w = item["observation.images.wrist"].numpy().transpose(1, 2, 0)
        sharp.append(sharpen(w))
        if i < 3:
            out = Path(__file__).resolve().parents[1] / "scene_checks" / f"{args.save}_ep{i}.png"
            out.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(out), cv2.cvtColor((w * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print(f"  样片 {out}")
    starts = np.array(starts)
    print("首帧起点（度）逐维 min .. max：")
    for j, n in enumerate(NAMES):
        print(f"  {n:20s} {starts[:, j].min():8.1f} .. {starts[:, j].max():8.1f}")
    print(f"腕部清晰度（Laplacian 方差）{min(sharp):.0f}~{max(sharp):.0f} 中位 {np.median(sharp):.0f}"
          f"   （训练集老机中位 52 / 新机实测 70）")


if __name__ == "__main__":
    main()
