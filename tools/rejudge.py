#!/usr/bin/env python3
import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""离线复核 trials.csv：把"机器判定"和"人工 y/n 覆盖"分开。

背景
----
eval_bench.py 在每次试验后会问 `回车=接受，y=强制成功，n=强制失败`，
人工按 y/n 会直接改写 verdict 列，但 moved_px / dist_px 仍是 judge() 的原始值。
2026-11-03 那次 act_v4 评测就留下了 7 行"dist 50~241px 却 SUCCESS"的记录——
那不是数据错位，是人工覆盖的痕迹。

本脚本按 judge() 的规则重算一遍，不改动任何文件，只输出对照表 + 差异行。
- 新版 trials.csv 有 `verdict_auto`（机器判定）和 `still`（末段是否静止）列，
  可以直接对齐；
- 旧版没有这两列，`still` 视为 True，所以"规则成功率"是**上界**。

用法
----
  python tools/rejudge.py eval_results/20261103_211720
  python tools/rejudge.py --all
  python tools/rejudge.py <dir> --place 321.8,325.0
"""
import argparse
import csv
from collections import OrderedDict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "eval_results"
PLACE = (321.8, 325.0)
MOVE_OK = 40.0
DIST_OK = 30.0
PARTIAL_MOVE = 20.0


def rule_verdict(moved, dist, still=True):
    """复刻 eval_bench.judge() 的判定。"""
    if moved >= MOVE_OK and dist is not None and dist <= DIST_OK and still:
        return "SUCCESS"
    if moved > PARTIAL_MOVE:
        return "PARTIAL"
    return "FAIL"


def fnum(x, nd=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "-"
    if x != x:
        return "-"
    return f"{x:.{nd}f}"


def cell(r, key):
    v = r.get(key)
    return None if v in (None, "", "-") else v


def audit(d):
    p = Path(d) / "trials.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("verdict") not in (None, "DRY")]
    if not rows:
        return None
    per = OrderedDict()
    diffs = []
    has_auto = any(cell(r, "verdict_auto") for r in rows)
    has_still = any(cell(r, "still") for r in rows)
    for r in rows:
        ck = r["checkpoint"]
        moved = float(r["moved_px"] or 0)
        dist = float(r["dist_px"]) if cell(r, "dist_px") is not None else None
        if dist is not None and dist < 0:
            dist = None
        still = True
        if cell(r, "still") is not None:
            still = bool(int(float(r["still"])))
        rule = rule_verdict(moved, dist, still)
        auto = cell(r, "verdict_auto")
        rec = r["verdict"]
        e = per.setdefault(ck, dict(n=0, rec_succ=0, auto_succ=0, rule_succ=0, over=0,
                                   near=0, near_succ=0))
        e["n"] += 1
        if cell(r, "start_near_target") is not None and float(r["start_near_target"] or 0) > 0:
            e["near"] += 1
            e["near_succ"] += rec == "SUCCESS"
        e["rec_succ"] += rec == "SUCCESS"
        e["auto_succ"] += (auto or rule) == "SUCCESS"
        e["rule_succ"] += rule == "SUCCESS"
        changed = (auto or rule) != rec if auto else rule != rec
        e["over"] += changed
        if changed:
            diffs.append((ck, r["trial"], rec, auto or "-", rule, moved, dist,
                          fnum(r.get("arm_err")), fnum(r.get("ticks"), 0)))
    return dict(dir=Path(d).name, per=per, diffs=diffs, n=len(rows),
                has_auto=has_auto, has_still=has_still)


def show(a, place):
    tag = []
    tag.append("verdict_auto=有" if a["has_auto"] else "verdict_auto=无(旧格式)")
    tag.append("still=有" if a["has_still"] else "still=无(按 True 估)")
    print(f"\n=== {a['dir']}  n={a['n']}  落点目标 ({place[0]},{place[1]})px  "
          f"[{', '.join(tag)}]")
    print(f"{'ckpt':>7} {'n':>3} {'记录成功':>12} {'机器判定':>12} "
          f"{'规则成功':>12} {'人工改判':>6}")
    for ck, e in a["per"].items():
        def pct(k):
            return f"{e[k]}/{e['n']} ({e[k]/e['n']*100:.0f}%)"
        line = (f"{ck:>7} {e['n']:>3} {pct('rec_succ'):>12} {pct('auto_succ'):>12} "
                f"{pct('rule_succ'):>12} {e['over']:>6}")
        if e["near"]:
            ok = e["rec_succ"] - e["near_succ"]
            tot = e["n"] - e["near"]
            line += f"   剔掉'方块已在落点'( {e['near']} 次) -> {ok}/{tot}"
        print(line)
    if a["diffs"]:
        print("  人工改判 / 与规则不符的行：")
        print(f"    {'ckpt':>6} {'#':>3} {'记录':>8} {'机器':>8} {'规则':>8} "
              f"{'moved':>7} {'dist':>7} {'arm_err':>8} {'ticks':>6}")
        for ck, t, rec, auto, rule, moved, dist, ae, tk in a["diffs"]:
            print(f"    {ck:>6} {t:>3} {rec:>8} {auto:>8} {rule:>8} "
                  f"{moved:>7.1f} {-1 if dist is None else dist:>7.1f} "
                  f"{ae:>8} {tk:>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="eval_results/<时间戳> 目录")
    ap.add_argument("--all", action="store_true", help="扫 eval_results 下所有目录")
    ap.add_argument("--place", default=None, help="落点目标 x,y（默认 321.8,325.0）")
    a = ap.parse_args()
    place = PLACE
    if a.place:
        xs = a.place.replace(" ", "").split(",")
        place = (float(xs[0]), float(xs[1]))
    dirs = list(a.dirs)
    if a.all or not dirs:
        dirs = [str(d) for d in sorted(RESULTS.iterdir()) if (d / "trials.csv").exists()]
    n_ok = 0
    for d in dirs:
        r = audit(d)
        if r is None:
            print(f"[skip] {d}: 没有可用的 trials.csv")
            continue
        show(r, place)
        n_ok += 1
    if not n_ok:
        raise SystemExit("没有可审计的 trials.csv")


if __name__ == "__main__":
    main()
