#!/usr/bin/env python3
"""评测结果报告：把 trials.csv 变成能看出问题在哪的表。

比 eval_bench.summary() 多出来的东西
------------------------------------
1. 分起点：每个起点单独一行，直接看出"是 P1 不行还是整体不行"
2. 分失败类型：完全没动 / 微动 / 搬了但没送达 / 落点抖动
3. 落点偏移：终点均值相对示范落点的 dx/dy，px 和 cm 都给
4. 步数趋势：多个 checkpoint 时一行一个点，看成功率是否随步数走

用法
----
  python eval_report.py --dir eval_results/20261031_200536
  python eval_report.py --dir eval_results/20261031_200536 --starts "P1:192,158;P2:258,172"
  python eval_report.py --all                 # 扫 eval_results 下所有目录
"""
import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

PX_PER_CM = 13.3
RESULTS = Path("./results")


# ---------------------------------------------------------------- 工具

def fnum(x, nd=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "-"
    if x != x:                      # NaN
        return "-"
    return f"{x:.{nd}f}"


def load_trials(d: Path):
    p = d / "trials.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_meta(d: Path):
    p = d / "meta.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def parse_starts(spec):
    out = []
    if not spec:
        return out
    for tok in str(spec).split(";"):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            name, coords = tok.split(":", 1)
        else:
            name, coords = tok, tok
        xs = [v for v in coords.replace(" ", "").split(",") if v]
        if len(xs) != 2:
            continue
        out.append((name.strip() or f"({xs[0]},{xs[1]})", (float(xs[0]), float(xs[1]))))
    return out


def cluster_starts(rows, radius=30.0):
    """没有 meta 时，按起点坐标聚类，中心排序后命名 S1..Sk。"""
    pts = [(float(r["start_x"]), float(r["start_y"])) for r in rows]
    centers = []
    for x, y in pts:
        for c in centers:
            if (x - c[0]) ** 2 + (y - c[1]) ** 2 <= radius ** 2:
                break
        else:
            centers.append((x, y))
    centers.sort(key=lambda t: (round(t[1] / radius), t[0]))
    return [(f"S{i+1}", c) for i, c in enumerate(centers)]


def assign(r, starts):
    """把一条 trial 归到最近的起点；超出 45px 记为 '?'。"""
    x, y = float(r["start_x"]), float(r["start_y"])
    best, bd = None, 1e9
    for name, (sx, sy) in starts:
        d = ((x - sx) ** 2 + (y - sy) ** 2) ** 0.5
        if d < bd:
            best, bd = name, d
    return (best if bd <= 45.0 else "?"), bd


def taxonomy(r):
    """失败类型：用来区分"没出手"和"送到了但没停对"。"""
    v = r["verdict"]
    moved = float(r["moved_px"] or 0)
    dist = float(r["dist_px"] or -1)
    if v == "SUCCESS":
        return "成功"
    if moved < 20:
        return "完全没动"
    if moved < 40:
        return "微动(<40px)"
    if dist > 30:
        return "搬了没送达"
    return "到位但判失败"


# ---------------------------------------------------------------- 报告

def build_report(d: Path, starts=None, place=None, verbose=True):
    d = Path(d)
    rows = load_trials(d)
    if not rows:
        print(f"!! {d} 里没有 trials.csv")
        return ""

    meta = load_meta(d) or {}
    if starts is None:
        starts = parse_starts(meta.get("starts"))
    if not starts:
        starts = cluster_starts(rows)
    if place is None:
        place = tuple(meta.get("place") or (321.8, 325.0))

    steps, seen = [], set()
    for r in rows:
        s = int(r["checkpoint"])
        if s not in seen:
            seen.add(s)
            steps.append(s)
    steps.sort()

    by = defaultdict(list)
    for r in rows:
        sp, dpx = assign(r, starts)
        r["_sp"] = sp
        r["_sp_err"] = dpx
        r["_tax"] = taxonomy(r)
        by[(int(r["checkpoint"]), sp)].append(r)

    L = []
    L.append("# ACT 评测报告")
    L.append("")
    L.append(f"- 目录: `{d.name}`")
    L.append(f"- 起点: {'  '.join(f'{n}({x:.0f},{y:.0f})' for n, (x, y) in starts)}")
    L.append(f"- 落点目标: ({place[0]:.1f}, {place[1]:.1f})")
    if meta:
        L.append(f"- 参数: trials={meta.get('trials')} duration={meta.get('duration')} "
                 f"fps={meta.get('fps')} n_exec={meta.get('n_exec')} 解析度={meta.get('fps')}")
    L.append("")

    # ---- 1. 总览
    L.append("## 1. 总览")
    L.append("")
    L.append("| checkpoint | n | 成功率 | 完全没动 | 微动 | 搬了没送达 | 到位但判失败 |")
    L.append("|---|---|---|---|---|---|---|")
    for s in steps:
        g = [r for r in rows if int(r["checkpoint"]) == s]
        n = len(g)
        succ = sum(1 for r in g if r["verdict"] == "SUCCESS")
        tax = defaultdict(int)
        for r in g:
            tax[r["_tax"]] += 1
        L.append(f"| {s:06d} | {n} | **{succ / n * 100:.0f}%** "
                 f"| {tax['完全没动']} | {tax['微动(<40px)']} | {tax['搬了没送达']} "
                 f"| {tax['到位但判失败']} |")
    L.append("")

    # ---- 1.1 人工改判提示
    ovr = [r for r in rows if r["verdict"] == "SUCCESS" and (
        float(r["moved_px"] or 0) < 40
        or float(r["dist_px"] or -1) < 0
        or float(r["dist_px"] or 0) > 30)]
    if ovr:
        detail = "、".join(f"{int(r['checkpoint']):06d}#{r['trial']}" for r in ovr)
        L.append(f"> ⚠️ 有 {len(ovr)} 行是人工把判定改成 SUCCESS（按 judge 规则不成立）：{detail}。"
                 f"上表成功率含人工改判；严格口径参见 tools/rejudge.py。")
        L.append("")

    # ---- 2. 分起点
    L.append("## 2. 分起点（成功数 / 总数）")
    L.append("")
    head = "| checkpoint | " + " | ".join(n for n, _ in starts) + " |"
    L.append(head)
    L.append("|" + "---|" * (len(starts) + 1))
    for s in steps:
        cells = []
        for name, _xy in starts:
            g = by.get((s, name), [])
            if not g:
                cells.append("-")
            else:
                ok = sum(1 for r in g if r["verdict"] == "SUCCESS")
                cells.append(f"{ok}/{len(g)}")
        L.append(f"| {s:06d} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 3. 起点实际摆放误差
    L.append("## 3. 起点摆放误差（记录点 vs 目标点）")
    L.append("")
    L.append("| checkpoint | " + " | ".join(n for n, _ in starts) + " |")
    L.append("|" + "---|" * (len(starts) + 1))
    for s in steps:
        cells = []
        for name, _xy in starts:
            g = by.get((s, name), [])
            cells.append(f"{st.mean(r['_sp_err'] for r in g):.0f}px" if g else "-")
        L.append(f"| {s:06d} | " + " | ".join(cells) + " |")
    L.append("")

    # ---- 4. 落点质量
    L.append("## 4. 落点质量（只统计 SUCCESS）")
    L.append("")
    L.append("| checkpoint | n | 落点 dx | 落点 dy | 距目标(cm) | 离散 σ(cm) |")
    L.append("|---|---|---|---|---|---|")
    for s in steps:
        g = [r for r in rows if int(r["checkpoint"]) == s and r["verdict"] == "SUCCESS"]
        if not g:
            L.append(f"| {s:06d} | 0 | - | - | - | - |")
            continue
        ends = [(float(r["end_x"]), float(r["end_y"])) for r in g]
        dx = st.mean(e[0] for e in ends) - place[0]
        dy = st.mean(e[1] for e in ends) - place[1]
        off = (dx * dx + dy * dy) ** 0.5 / PX_PER_CM
        sig = ((st.pstdev([e[0] for e in ends]) ** 2 +
                st.pstdev([e[1] for e in ends]) ** 2) ** 0.5) / PX_PER_CM if len(g) > 1 else 0.0
        L.append(f"| {s:06d} | {len(g)} | {dx:+.0f} | {dy:+.0f} | {off:.1f} | {sig:.1f} |")
    L.append("")

    # ---- 5. 步数趋势
    if len(steps) > 1:
        L.append("## 5. 步数趋势")
        L.append("")
        L.append("| checkpoint | 成功率 | moved 中位 | dist 中位 | arm_err 中位 | 平均耗时(s) |")
        L.append("|---|---|---|---|---|---|")
        for s in steps:
            g = [r for r in rows if int(r["checkpoint"]) == s]
            ok = sum(1 for r in g if r["verdict"] == "SUCCESS") / len(g) * 100
            L.append(f"| {s:06d} | {ok:.0f}% "
                     f"| {st.median(float(r['moved_px'] or 0) for r in g):.0f} "
                     f"| {st.median(float(r['dist_px'] or 0) for r in g):.0f} "
                     f"| {st.median(float(r['arm_err'] or 0) for r in g):.1f} "
                     f"| {st.mean(float(r['duration_s'] or 0) for r in g):.1f} |")
        L.append("")

    # ---- 6. 逐条明细（失败优先）
    L.append(f"## {5 if len(steps) > 1 else 5}. 明细（失败在前）")
    L.append("")
    L.append("| # | ckpt | 起点 | 判定 | 类型 | start | end | moved | dist | arm_err |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    order = {"FAIL": 0, "PARTIAL": 1, "SUCCESS": 2}
    for r in sorted(rows, key=lambda r: (order.get(r["verdict"], 9),
                                         int(r["checkpoint"]), int(r["trial"]))):
        L.append(f"| {r['trial']} | {int(r['checkpoint']):06d} | {r['_sp']} | {r['verdict']} "
                 f"| {r['_tax']} | ({float(r['start_x']):.0f},{float(r['start_y']):.0f}) "
                 f"| ({float(r['end_x']):.0f},{float(r['end_y']):.0f}) "
                 f"| {fnum(r['moved_px'], 0)} | {fnum(r['dist_px'], 0)} "
                 f"| {fnum(r['arm_err'])} |")
    L.append("")

    txt = "\n".join(L)
    (d / "summary_v2.md").write_text(txt, encoding="utf-8")

    if verbose:
        print("\n" + txt)
        print(f"报告: {d / 'summary_v2.md'}")
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--all", action="store_true", help="处理 eval_results 下所有目录")
    ap.add_argument("--starts", default=None)
    ap.add_argument("--place", type=float, nargs=2, default=None)
    a = ap.parse_args()
    starts = parse_starts(a.starts) or None
    place = tuple(a.place) if a.place else None

    if a.all:
        dirs = sorted([p for p in RESULTS.iterdir() if p.is_dir() and (p / "trials.csv").exists()])
        for p in dirs:
            print(f"\n########## {p.name} ##########")
            build_report(p, starts=starts, place=place)
    else:
        if not a.dir:
            raise SystemExit("需要 --dir 或 --all")
        build_report(Path(a.dir), starts=starts, place=place)


if __name__ == "__main__":
    main()
