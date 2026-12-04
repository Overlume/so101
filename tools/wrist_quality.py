import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""腕部画面质量对比：清晰度（Laplacian 方差）、对比度曲线（分位数）、与数据集分位数对照。"""
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v3")
SC = Path("./scene_checks")
CACHE = Path("/tmp/wrist_check_cache")

st = json.loads((ROOT / "meta" / "stats.json").read_text())["observation.images.wrist"]


def flat(v):
    return np.asarray(v, dtype=np.float64).ravel()


def sharp(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


ref = cv2.imread(str(SC / "wrist_cam_check_ref.png"))
live = cv2.imread(str(SC / "wrist_cam_check_live.png"))
print("清晰度（Laplacian 方差，越大越锐）:  训练中位图 %.1f   现场 %.1f   比 %.2f"
      % (sharp(ref), sharp(live), sharp(live) / sharp(ref)))

frames = sorted(CACHE.glob("*.png"))[:20]
if frames:
    v = [sharp(cv2.imread(str(p))) for p in frames]
    print("  同位姿训练帧 k=%d: 中位 %.1f  p10 %.1f  p90 %.1f（现场在分布中的位置: %.0f%%）"
          % (len(v), np.median(v), np.percentile(v, 10), np.percentile(v, 90),
             100 * np.mean(np.array(v) < sharp(live))))

print("\n亮度分位数（全通道合并，0..255）:")
qs = [1, 10, 50, 90, 99]
for tag, name, img in [("dataset(q01/10/50/90/99)", None, None),
                       ("train-median", None, ref), ("live", None, live)]:
    if img is None:
        vals = [np.mean(flat(st[k])) * 255 for k in ["q01", "q10", "q50", "q90", "q99"]]
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
        vals = [np.percentile(g, q) for q in qs]
    print("  %-26s " % tag + "  ".join("%6.1f" % v for v in vals))

# 逐通道均值/标准差再复算一次，便于写文档
print("\n逐通道 (mean/std, 0..255):")
for tag, img in [("train-median", ref), ("live", live)]:
    print("  %-13s " % tag + "  ".join(
        "%s %.1f/%.1f" % (ch, img[:, :, i].mean(), img[:, :, i].std())
        for i, ch in enumerate("BGR")))
print("  dataset       " + "  ".join(
    "%s %.1f/%.1f" % (ch, flat(st["mean"])[i] * 255, flat(st["std"])[i] * 255)
    for i, ch in enumerate("BGR")))
