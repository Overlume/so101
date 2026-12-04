import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""用数据集 stats.json 的腕部图像统计，算现场画面在网络输入尺度上的 z 偏移。"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v3")
SC = Path("./scene_checks")

st = json.loads((ROOT / "meta" / "stats.json").read_text())
key = "observation.images.wrist"
w = st[key]
print("stats.json keys:", [k for k in st][:6], "...")
print("wrist 统计项:", list(w))


def flat(v):
    """stats 里可能是 [c] / [c,1,1] / [1,c,1,1]，一律取第 c 通道标量。"""
    a = np.asarray(v, dtype=np.float64).ravel()
    return a


mean = flat(w["mean"])
std = flat(w["std"])
print("mean 原始形状", np.asarray(w["mean"]).shape, "->", mean)
print("std  原始形状", np.asarray(w["std"]).shape, "->", std)

print("\ndataset wrist 统计 (0..1):")
for i, ch in enumerate("BGR"):
    print(f"  {ch}: mean {mean[i]:.4f}  std {std[i]:.4f}")

print("\n现场画面 vs 数据集（z = (画面均值 - ds均值)/ds标准差）:")
for tag, name in [("live", "wrist_cam_check_live.png"),
                  ("train-median", "wrist_cam_check_ref.png")]:
    img = cv2.imread(str(SC / name)).astype(np.float32) / 255.0
    print(f"  [{tag}]")
    for i, ch in enumerate("BGR"):
        mu = float(img[:, :, i].mean())
        sd = float(img[:, :, i].std())
        print(f"    {ch}: mean {mu:.4f}  z {(mu-mean[i])/std[i]:+.2f}   "
              f"std {sd:.4f}  画面/ds {sd/std[i]:.2f}")
