#!/usr/bin/env python3
"""场景重叠度检查：把「当前相机画面」和「训练数据集的起始画面」做定量比对。

为什么需要它
------------
策略只在"看起来像训练集"的场景里才可靠。桌面被碰歪、方块换了位置、多了鼠标/手、
补光灯开没开，都会让图像分布偏移，机器人随即乱来 —— 而且肉眼判断"差不多"毫无说服力。

两类数字：
  1) 像素级：mean|diff| / 重叠率 / SSIM / 边缘 IoU / 颜色直方图相关 / 亮度差
  2) 物体级：橙色方块的中心、面积，以及**方块位置在训练集里的分布**（均值±标准差）

关键设计：基准线来自数据集自身。
  - 像素基准：抽 N 条示范的同一帧两两互相比对，得到"正常的场景波动范围"。
  - 位置基准：所有抽样帧的方块中心构成一个点云，live 的方块位置偏离这个点云
    多少，比任何固定阈值都可靠。
注意：中位图（median）只用于背景对比；方块位置在每条示范里本来就不同，
      中位图会把方块糊成一团模糊的橙色，所以物体级比较不用中位图。

用法
----
    python scene_overlap.py                       # 两台相机都查
    python scene_overlap.py --cams overhead
    python scene_overlap.py --frame 60            # 比该集第 60 帧（默认 0 = 起始位姿）
    python scene_overlap.py --samples 12          # 基准线抽样条数
    python scene_overlap.py --no-live --live-png /tmp/a.png   # 用已有照片代替现场拍
    python scene_overlap.py --episodes 0,5,9      # 指定参与基准线的集号

输出
----
    <save-dir>/scene_overlap_<cam>.png   对比图
    <save-dir>/live_<cam>.png            现场原始画面
    <save-dir>/scene_report.json         全部数字
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- 基础 IO

def load_episodes(root: Path) -> pd.DataFrame:
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        raise SystemExit(f"找不到 episodes 元数据：{root}/meta/episodes")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def video_path(root: Path, ep: pd.Series, cam: str) -> Path:
    ci = int(ep[f"videos/observation.images.{cam}/chunk_index"])
    fi = int(ep[f"videos/observation.images.{cam}/file_index"])
    return (root / "videos" / f"observation.images.{cam}"
            / f"chunk-{ci:03d}" / f"file-{fi:03d}.mp4")


def dataset_frame(root: Path, ep: pd.Series, cam: str, frame: int, cache: Path,
                  fps: float = 30.0) -> np.ndarray:
    """取某集第 frame 帧。视频是 AV1，cv2 不能 seek，只能靠 ffmpeg 抽帧。"""
    t = float(ep[f"videos/observation.images.{cam}/from_timestamp"]) + frame / fps
    src = video_path(root, ep, cam)
    out = cache / f"{cam}_ep{int(ep['episode_index']):04d}_f{frame:04d}.png"
    if not out.exists():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(src),
             "-frames:v", "1", "-y", str(out)],
            check=True,
        )
    img = cv2.imread(str(out))
    if img is None:
        raise SystemExit(f"ffmpeg 未能取出帧：{src} @ {t:.2f}s")
    return img


def grab_live(dev: str, w=640, h=480, fps=30, frames=10):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        cap.release()
        return None
    img = None
    for _ in range(frames):
        ok, f = cap.read()
        if ok:
            img = f
    cap.release()
    return img

# ---------------------------------------------------------------- 相似度指标

def mad(a, b):
    """平均绝对差，归一化到 0..1。"""
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean() / 255.0)


def overlap_ratio(a, b, tol=25):
    """逐像素最大通道差 <= tol 的比例，即"重叠度"。"""
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float((d <= tol).mean())


def brightness(img):
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ssim(a, b, sigma=1.5):
    """单尺度 SSIM（numpy/cv2 实现，环境里没有 skimage）。"""
    x, y = _to_gray(a), _to_gray(b)
    k = int(sigma * 4) | 1
    g = cv2.GaussianBlur

    def blur(z):
        return g(z, (k, k), sigma, borderType=cv2.BORDER_REFLECT)

    mx, my = blur(x), blur(y)
    mxx, myy, mxy = blur(x * x), blur(y * y), blur(x * y)
    vx, vy = mxx - mx * mx, myy - my * my
    vxy = mxy - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * mx * my + c1) * (2 * vxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s.mean())


def edge_iou(a, b, tol_px=2):
    """边缘 IoU，两侧各膨胀一次取对称平均，容忍 ±tol_px 的定位偏差。"""
    ea = cv2.Canny(_to_gray(a).astype(np.uint8), 50, 150) > 0
    eb = cv2.Canny(_to_gray(b).astype(np.uint8), 50, 150) > 0
    if not ea.any() or not eb.any():
        return 0.0
    kn = np.ones((2 * tol_px + 1,) * 2, np.uint8)
    xd = cv2.dilate(ea.astype(np.uint8), kn) > 0
    yd = cv2.dilate(eb.astype(np.uint8), kn) > 0
    inter = np.logical_and(ea, yd).sum() + np.logical_and(eb, xd).sum()
    return float(inter / max(ea.sum() + eb.sum(), 1))


def hsv_corr(a, b):
    """HSV 二维直方图相关性，对光照/色温的整体变化敏感。"""
    def h(img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [36, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist
    return float(cv2.compareHist(h(a), h(b), cv2.HISTCMP_CORREL))

# ---------------------------------------------------------------- 物体级：橙色方块

ORANGE_LO = np.array([3, 110, 70])
ORANGE_HI = np.array([28, 255, 255])


def cube_info(img):
    """返回 (mask, centroid, area, bbox)。找不到就返回 (零掩码, None, 0, None)。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, ORANGE_LO, ORANGE_HI)
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask, None, 0.0, None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 120:                       # 太小，多半是噪声或反光
        return mask, None, area, None
    m = np.zeros_like(mask)
    cv2.drawContours(m, [c], -1, 255, -1)
    mm = cv2.moments(c)
    return m, (mm["m10"] / mm["m00"], mm["m01"] / mm["m00"]), area, cv2.boundingRect(c)


def cube_cluster(frames):
    """把各集起始帧里的方块中心收集成点云，作为"方块该在哪"的分布。"""
    pts, areas, masks = [], [], []
    for ep, img in frames:
        m, c, a, _ = cube_info(img)
        if c is not None:
            pts.append((ep, c[0], c[1]))
            areas.append(a)
            masks.append(m)
    if not pts:
        return None
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    return {
        "n": len(pts),
        "mean": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "std": [round(float(xs.std()), 1), round(float(ys.std()), 1)],
        "min": [round(float(xs.min()), 1), round(float(ys.min()), 1)],
        "max": [round(float(xs.max()), 1), round(float(ys.max()), 1)],
        "area_mean": round(float(np.mean(areas)), 1),
        "points": [[int(e), round(x, 1), round(y, 1)] for e, x, y in pts],
    }

# ---------------------------------------------------------------- 可视化

def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                cv2.LINE_AA)
    return img


def compose(train, live, diff_heat, overlay, mask_b, cluster, cube_live, strip_text, strip_h=30):
    h, w = train.shape[:2]
    vis_a = np.zeros((mask_b.shape[0], mask_b.shape[1], 3), np.uint8)
    vis_b = cv2.cvtColor(mask_b, cv2.COLOR_GRAY2BGR)
    if cluster is not None:                      # 训练集方块中心点云 + live 位置
        for _, x, y in cluster["points"]:
            cv2.circle(vis_a, (int(x), int(y)), 3, (0, 200, 0), -1)
        mx, my = cluster["mean"]
        cv2.circle(vis_a, (int(mx), int(my)), 8, (0, 255, 255), 2)
    if cube_live is not None:
        cv2.drawMarker(vis_b, (int(cube_live[0]), int(cube_live[1])), (0, 0, 255),
                       cv2.MARKER_CROSS, 24, 2)

    panel = np.zeros((h * 2 + strip_h, w * 3, 3), np.uint8)
    panel[0:h, 0:w] = label(train, "train (dataset median)")
    panel[0:h, w:2 * w] = label(live, "live")
    panel[0:h, 2 * w:3 * w] = label(diff_heat, "abs diff heat")
    panel[h:2 * h, 0:w] = label(overlay, "overlay  R=train  G=live")
    panel[h:2 * h, w:2 * w] = label(vis_a, "dataset cube cloud")
    panel[h:2 * h, 2 * w:3 * w] = label(vis_b, "live cube mask")
    panel[2 * h:, :] = 30
    cv2.putText(panel, strip_text, (10, h * 2 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (0, 255, 255), 1, cv2.LINE_AA)
    return panel

# ---------------------------------------------------------------- 主流程

def analyze_cam(cam, root, frame, live_img, samples, cache, save_dir, fps):
    refs = []
    for _, ep in samples.iterrows():
        try:
            refs.append((int(ep["episode_index"]),
                         dataset_frame(root, ep, cam, frame, cache, fps)))
        except Exception as exc:
            print(f"  [{cam}] ep{int(ep['episode_index'])} 抽帧失败: {exc}")
    if not refs:
        raise SystemExit("没有任何可用的训练帧")

    h0, w0 = refs[0][1].shape[:2]
    refs = [(i, im if im.shape[:2] == (h0, w0) else cv2.resize(im, (w0, h0)))
            for i, im in refs]
    if live_img is not None and live_img.shape[:2] != (h0, w0):
        live_img = cv2.resize(live_img, (w0, h0))

    median = np.median(np.stack([r[1] for r in refs]), axis=0).astype(np.uint8)

    pair = [mad(refs[i][1], refs[j][1])
            for i in range(len(refs)) for j in range(i + 1, len(refs))]
    pair = np.array(pair) if pair else np.array([0.0])

    res = {
        "camera": cam,
        "n_reference_episodes": len(refs),
        "episodes_used": [i for i, _ in refs],
        "dataset_self": {
            "mad_mean": round(float(pair.mean()), 4),
            "mad_p90": round(float(np.percentile(pair, 90)), 4),
            "mad_max": round(float(pair.max()), 4),
            "brightness_mean": round(float(np.mean([brightness(r[1]) for r in refs])), 1),
        },
        "cube_cluster": cube_cluster(refs),
    }

    if res["cube_cluster"] is None:
        res["cube_cluster_note"] = "训练帧里没检出橙色方块（方块不在视野？色相范围要调）"

    if live_img is None:
        res["error"] = "相机没有取到画面"
        return res, None

    per_ep = []
    for idx, ref in refs:
        per_ep.append({"episode": idx,
                       "mad": round(mad(ref, live_img), 4),
                       "overlap": round(overlap_ratio(ref, live_img), 4),
                       "ssim": round(ssim(ref, live_img), 4)})
    per_ep.sort(key=lambda r: r["mad"])
    lmad = np.array([r["mad"] for r in per_ep])

    live_mask, live_cen, live_area, _ = cube_info(live_img)

    res.update({
        "live_vs_median": {
            "mad": round(mad(median, live_img), 4),
            "overlap": round(overlap_ratio(median, live_img), 4),
            "ssim": round(ssim(median, live_img), 4),
            "edge_iou": round(edge_iou(median, live_img), 4),
            "hsv_corr": round(hsv_corr(median, live_img), 4),
            "brightness_live": round(brightness(live_img), 1),
            "brightness_delta": round(brightness(live_img)
                                      - float(np.mean([brightness(r[1]) for r in refs])), 1),
        },
        "live_vs_episodes": {
            "best_episode": per_ep[0]["episode"],
            "mad_best": per_ep[0]["mad"],
            "mad_median": round(float(np.median(lmad)), 4),
            "mad_worst": round(float(lmad.max()), 4),
            "overlap_best": per_ep[0]["overlap"],
            "ssim_best": per_ep[0]["ssim"],
            "detail": per_ep,
        },
        "live_cube": {"centroid": None if live_cen is None
                      else [round(live_cen[0], 1), round(live_cen[1], 1)],
                      "area": round(live_area, 1)},
    })

    # ---- 位置判定
    cube = {"train_cluster": res["cube_cluster"], "live": res["live_cube"],
            "dist_from_mean_px": None, "dist_in_std": None, "verdict": None}
    cl = res["cube_cluster"]
    pos_ok = None
    if cl and live_cen is not None:
        mx, my = cl["mean"]
        d = float(np.hypot(live_cen[0] - mx, live_cen[1] - my))
        scale = max(cl["std"][0], cl["std"][1], 1.0)
        cube["dist_from_mean_px"] = round(d, 1)
        cube["dist_in_std"] = round(d / scale, 2)
        pos_ok = d <= max(2.0 * scale, 12.0)
        cube["verdict"] = "within dataset spread" if pos_ok else "OUTSIDE dataset spread"
    res["cube"] = cube

    # ---- 像素判定
    p90 = res["dataset_self"]["mad_p90"]
    m = res["live_vs_median"]["mad"]
    pix_ok = m <= p90 * 1.5
    res["verdict_ratio"] = round(m / p90, 2) if p90 > 0 else None

    if pos_ok is False:
        verdict_cn, verdict_en = "场景不一致：方块位置落在训练分布之外", "CUBE POSITION OFF"
    elif not pix_ok:
        verdict_cn, verdict_en = "场景不一致：整体画面偏离（亮度/视角/物体）", "IMAGE OFF"
    elif cube["dist_from_mean_px"] is None:
        verdict_cn, verdict_en = "画面一致，但未检出方块（位置未验证）", "IMAGE OK, NO CUBE"
    else:
        verdict_cn, verdict_en = "一致", "OK"
    res["verdict"] = verdict_cn

    diff = np.abs(median.astype(np.int16) - live_img.astype(np.int16)).max(axis=2)
    heat = cv2.applyColorMap(np.clip(diff, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    overlay = np.zeros_like(median)
    overlay[..., 2] = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    overlay[..., 1] = cv2.cvtColor(live_img, cv2.COLOR_BGR2GRAY)

    strip = (f"{cam}: mad={m:.3f} (p90 {p90:.3f}) overlap="
             f"{res['live_vs_median']['overlap']:.1%} ssim={res['live_vs_median']['ssim']:.3f} "
             f"edgeIOU={res['live_vs_median']['edge_iou']:.3f} | "
             f"cube d={cube['dist_from_mean_px']}px ({cube['dist_in_std']} sigma) | {verdict_en}")
    panel = compose(median, live_img, heat, overlay, live_mask, cl, live_cen, strip)
    out_png = save_dir / f"scene_overlap_{cam}.png"
    cv2.imwrite(str(out_png), panel)
    res["figure"] = str(out_png)
    return res, panel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root",
                    default="/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2")
    ap.add_argument("--cams", default="overhead,wrist")
    ap.add_argument("--frame", type=int, default=0, help="比对每集第几帧（0=起始位姿）")
    ap.add_argument("--samples", type=int, default=10, help="基准线抽样集数")
    ap.add_argument("--episodes", default=None, help="逗号分隔，指定基准线集号")
    ap.add_argument("--live", dest="live", action="store_true", default=True)
    ap.add_argument("--no-live", dest="live", action="store_false")
    ap.add_argument("--live-png", default=None, help="用图片代替现场拍摄")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--save-dir", default="./scene_checks")
    args = ap.parse_args()

    root = Path(args.dataset_root)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(tempfile.gettempdir()) / "scene_overlap_cache"
    cache.mkdir(parents=True, exist_ok=True)

    eps_all = load_episodes(root)
    print(f"数据集: {root}  共 {len(eps_all)} 集", flush=True)
    cams = [c.strip() for c in args.cams.split(",") if c.strip()]

    if args.episodes:
        want = [int(x) for x in args.episodes.split(",")]
        samples = eps_all[eps_all["episode_index"].isin(want)]
    elif args.samples >= len(eps_all):
        samples = eps_all
    else:
        idx = np.linspace(0, len(eps_all) - 1, args.samples).round().astype(int)
        samples = eps_all.iloc[sorted(set(idx.tolist()))]

    report = {"dataset_root": str(root), "frame": args.frame, "cameras": {}}
    panels = []
    for cam in cams:
        print(f"\n=== {cam} ===", flush=True)
        live_img = None
        if args.live_png:
            live_img = cv2.imread(args.live_png)
            if live_img is None:
                print(f"  读不到 {args.live_png}", flush=True)
        elif args.live:
            dev = f"/dev/so101_{cam}"
            live_img = grab_live(dev, args.width, args.height, args.fps)
            if live_img is None:
                print(f"  {dev} 取不到画面（设备在不在？usbipd attach 了没？）", flush=True)
            else:
                cv2.imwrite(str(save_dir / f"live_{cam}.png"), live_img)
                print(f"  现场画面 -> live_{cam}.png", flush=True)

        res, panel = analyze_cam(cam, root, args.frame, live_img, samples, cache,
                                 save_dir, args.fps)
        report["cameras"][cam] = res
        if "error" in res:
            print(f"  !! {res['error']}", flush=True)
            continue

        s, lv, ev, cl, cu = (res["dataset_self"], res["live_vs_median"],
                             res["live_vs_episodes"], res["cube_cluster"], res["cube"])
        print(f"  基准线（数据集内部 {res['n_reference_episodes']} 集两两比对）:")
        print(f"    mean|diff| 均值 {s['mad_mean']:.3f}  p90 {s['mad_p90']:.3f}  "
              f"最大 {s['mad_max']:.3f}   亮度均值 {s['brightness_mean']:.1f}")
        print("  现场 vs 训练中位图:")
        print(f"    mean|diff| {lv['mad']:.3f}   重叠率(<=25/255) {lv['overlap']:.1%}   "
              f"SSIM {lv['ssim']:.3f}")
        print(f"    边缘 IoU {lv['edge_iou']:.3f}   颜色直方图相关 {lv['hsv_corr']:.3f}   "
              f"亮度 {lv['brightness_live']:.1f} ({lv['brightness_delta']:+.1f})")
        print(f"  现场 vs 各集: 最像 ep{ev['best_episode']} mad={ev['mad_best']:.3f}  "
              f"中位 {ev['mad_median']:.3f}  最差 {ev['mad_worst']:.3f}")
        if cl:
            print(f"  训练集方块位置: 均值 {cl['mean']} 标准差 {cl['std']}  "
                  f"范围 x[{cl['min'][0]},{cl['max'][0]}] y[{cl['min'][1]},{cl['max'][1]}]  "
                  f"({cl['n']} 个检出)")
        else:
            print(f"  训练集方块: 未检出 —— {res.get('cube_cluster_note','')}")
        if cu["live"]["centroid"]:
            print(f"  现场方块: 中心 {cu['live']['centroid']}  面积 {cu['live']['area']:.0f}")
            if cu["dist_from_mean_px"] is not None:
                print(f"    与训练均值相距 {cu['dist_from_mean_px']} px "
                      f"= {cu['dist_in_std']} 个标准差  -> {cu['verdict']}")
        else:
            print(f"  现场方块: 未检出（面积 {cu['live']['area']:.0f}）")
        print(f"  判定: {res['verdict']}", flush=True)
        if cam == "wrist" and res["verdict"] != "一致":
            print("    注: 腕部画面强烈依赖机械臂位姿。先把臂停到数据集起始位姿"
                  "（park 或 rollout 收尾自动归位）再比，这一项才准确。", flush=True)
        print(f"  对比图: {res['figure']}", flush=True)
        panels.append(panel)

    if len(panels) > 1:
        both = cv2.vconcat(panels)
        cv2.imwrite(str(save_dir / "scene_overlap_all.png"), both)
        report["combined_figure"] = str(save_dir / "scene_overlap_all.png")

    rp = save_dir / "scene_report.json"
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告: {rp}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
