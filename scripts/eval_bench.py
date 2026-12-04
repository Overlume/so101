#!/usr/bin/env python3
"""ACT 策略量化评测台：多个 checkpoint × 多次试验，自动判成功并写表。

为什么要它
----------
"感觉这个模型好一点" 不可比。训练步数、超参、数据版本之间要选一个，必须用
固定协议跑固定次数，算出成功率。这个脚本把"放方块 → 跑一个 episode → 判定
成功/失败 → 把机械臂送回起点"这一整套固定下来，逐次记录，最后出汇总表。

判定规则（全自动，用 overhead 相机跟踪橙色方块）
  SUCCESS : 方块从起点移动 >= 40px，且最终停在离"训练落点"<= 30px 处并且静止
  PARTIAL : 方块移动过，但没停在落点（掉在半路 / 被推出桌面）
  FAIL    : 方块基本没动（<= 20px）
操作员可以在自动判定后回车接受，或按 y/n 覆盖。

用法
----
  # 先空跑，只验证参数和判定逻辑，不碰硬件
  python eval_bench.py --dry --trials 3

  # 正式评测：3 个 checkpoint × 每个 5 次
  python eval_bench.py --checkpoints 070000,080000,100000 --trials 5 --duration 20

  # 单次试验超时 20s；判定落点用数据集实测值（默认 321.8,325.0）
  python eval_bench.py --checkpoints 100000 --trials 5 --place 321.8 325.0
"""

import argparse
import re
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import os
import select
import sys

import cv2
import numpy as np
import torch

import scene_overlap as so
from infer_act import CALIB, TASK, build_robot, park
from robust_io import CameraLink, read_observation, read_pose_bus, send_goal
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig

CKPT_ROOT = Path("/home/overlume/so101/so101-act-real/models/act-output/act_v5/checkpoints")
STARTS = {"A": (240, 200), "B": (273, 151), "C": (155, 169),
          "D": (201, 120), "E": (175, 246)}

DEFAULT_PLACE = (321.8, 325.0)   # 101 条示范实测的落点均值（overhead 像素）
PX_PER_CM = 13.3


# ---------------------------------------------------------------- 图像 / 判定

def cube_centroid(rgb):
    """overhead 的 RGB 帧 -> 橙色方块中心与面积。"""
    if rgb is None:
        return None, 0
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    _, c, area, _ = so.cube_info(bgr)
    return (None if c is None else (float(c[0]), float(c[1]))), int(area)


def judge(track, place, still_px=3.0, still_sec=1.0, hz=30.0):
    """track: [(t, x, y)] -> (verdict, 细节 dict)。"""
    if len(track) < 5:
        return "FAIL", {"reason": "方块几乎全程没被看到", "moved": 0.0, "dist": None}
    pts = np.array([[p[1], p[2]] for p in track])
    ts = np.array([p[0] for p in track])
    start = pts[0]
    end = pts[-1]
    moved = float(np.hypot(*(end - start)))
    dist = float(np.hypot(end[0] - place[0], end[1] - place[1]))
    n_still = int(still_sec * hz)
    tail = pts[-n_still:] if len(pts) >= n_still else pts
    still = float(np.abs(tail - tail.mean(axis=0)).max()) < still_px
    if moved >= 40.0 and dist <= 30.0 and still:
        v = "SUCCESS"
    elif moved > 20.0:
        v = "PARTIAL"
    else:
        v = "FAIL"
    return v, {"moved": moved, "dist": dist, "still": still,
               "end": (float(end[0]), float(end[1])),
               "start": (float(start[0]), float(start[1])),
               "seen_s": float(ts[-1] - ts[0])}


# ---------------------------------------------------------------- 策略

def load_policy(step):
    path = str(CKPT_ROOT / f"{int(step):06d}" / "pretrained_model")
    if not Path(path).exists():
        raise SystemExit(f"checkpoint 不存在：{path}")
    cfg = PreTrainedConfig.from_pretrained(path)
    pol = ACTPolicy.from_pretrained(path)
    pol.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path)
    return pol, pre, post, cfg


def act_batch(obs, state, names, task, pre):
    batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
    for cam in ("overhead", "wrist"):
        key = f"observation.images.{cam}"
        img = obs.get(key, obs.get(cam))
        if img is None:
            raise KeyError(f"no image for {cam}; keys={sorted(obs.keys())}")
        t = torch.from_numpy(np.ascontiguousarray(img)).float()
        if float(t.max()) > 1.5:
            t = t.div(255.0)
        if t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        batch[key] = t.unsqueeze(0)
    batch["task"] = [task]
    return pre(batch)


# ---------------------------------------------------------------- 主流程

class RetrySignal(Exception):
    """方块长时间没动 -> 让主循环回位重来。"""
    def __init__(self, span):
        super().__init__(f"span={span:.1f}px")
        self.span = float(span)


def run_trial(robot, links, names, pol, pre, post, args, start_pose, trial_no):
    """跑一次试验；返回 (verdict, info, track)。"""
    dt = 1.0 / args.fps
    queue, track = [], []
    t_beg = time.perf_counter()
    if getattr(args, "save_frames", None):
        os.makedirs(args.save_frames, exist_ok=True)
    jlog = []
    loop = time.perf_counter()
    last_step = loop
    n = 0
    t_end = loop + args.duration
    arm_err = float("nan")
    try:
        while time.perf_counter() < t_end:
            obs = read_observation(robot, links)
            now = time.perf_counter()
            if now - last_step > 1.0:          # 相机掉线后不要再追帧
                loop = now - n * dt
                queue.clear()
            last_step = now
            state = np.array([float(obs[k]) for k in names], dtype=np.float32)

            rgb = obs.get("observation.images.overhead", obs.get("overhead"))
            c, area = cube_centroid(rgb)
            if c is not None and area >= 300:
                track.append((now - t_end + args.duration, c[0], c[1]))
            if (getattr(args, "retry_enabled", False) and track
                    and (now - t_beg) >= args.retry_after):
                _span = max(float(np.hypot(px - track[0][1], py - track[0][2]))
                            for _, px, py in track)
                if _span < args.retry_move:
                    raise RetrySignal(_span)

            if getattr(args, "save_frames", None) and n % max(1, args.save_every) == 0:
                for _cam in ("overhead", "wrist"):
                    _img = obs.get(f"observation.images.{_cam}", obs.get(_cam))
                    if _img is not None:
                        cv2.imwrite(os.path.join(args.save_frames,
                                    f"t{trial_no:02d}_{n:04d}_{_cam}.png"),
                                    cv2.cvtColor(np.asarray(_img), cv2.COLOR_RGB2BGR))
            if not queue:
                batch = act_batch(obs, state, names, args.task, pre)
                with torch.no_grad():
                    chunk = post(pol.predict_action_chunk(batch))
                chunk_np = chunk[0].float().cpu().numpy()
                _start = 0
                if getattr(args, "trim_pause", False) and chunk_np.shape[0] > 1:
                    _dev = np.abs(chunk_np - chunk_np[0]).max(axis=1)
                    _mv = np.where(_dev > args.trim_thresh)[0]
                    if len(_mv):
                        _start = int(min(_mv[0], args.trim_max))
                        if n < 90 and _start > 0:
                            print(f"    [trim] 跳过开头 {_start} 帧静止段", flush=True)
                queue = [np.asarray(a, dtype=np.float32)
                         for a in chunk_np[_start:_start + args.n_exec]]
            target = queue.pop(0)
            jlog.append([n] + [float(v) for v in state] + [float(v) for v in target])
            robot.send_action({names[i]: float(target[i]) for i in range(len(names))})

            n += 1
            if n % 30 == 0:
                arm_err = float(np.abs(state - start_pose).max())
                v, info = judge(track, args.place, hz=args.fps)
                if v == "SUCCESS" and arm_err < 12.0:
                    print(f"    [early-stop] 已成功且已回位 arm_err={arm_err:.1f}", flush=True)
                    break
            sleep = loop + n * dt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
    except BaseException as exc:
        if isinstance(exc, RetrySignal):
            raise
        print(f"    ABORT: {type(exc).__name__}: {exc}", flush=True)

    if not track:
        obs = read_observation(robot, links)
        rgb = obs.get("observation.images.overhead", obs.get("overhead"))
        c, area = cube_centroid(rgb)
        if c is not None:
            track.append((args.duration, c[0], c[1]))
    try:
        arm_err = float(np.abs(read_pose_bus(robot, names) - start_pose).max())
    except Exception:
        pass
    verdict, info = judge(track, args.place, hz=args.fps)
    info["arm_err"] = arm_err
    info["ticks"] = n
    info["jlog"] = jlog
    return verdict, info, track



def wait_place(name, xy, countdown=0):
    """提示操作员把方块放到指定起点。

    countdown>0：倒计时自动开始，**期间按回车立即开始**（不等倒计时走完）；
                 没有 tty（管道/重定向）时退化为纯倒计时，行为和以前一致。
    countdown<=0：阻塞等待，摆好后按 Enter 开始。
    """
    tip = f"    >>> 请把方块放到 {name} 点 {xy} 的圈心"
    if countdown and countdown > 0:
        print(f"{tip}（摆好按回车立即开始）", flush=True)
        t_end = time.time() + float(countdown)
        isatty = sys.stdin.isatty()
        last = None
        while True:
            left = t_end - time.time()
            if left <= 0:
                print("\r    开始!                                ", flush=True)
                return
            shown = round(left, 1)
            if shown != last:
                print(f"\r    {left:4.1f}s 后自动开始（摆好按回车跳过）",
                      end="", flush=True)
                last = shown
            if isatty:
                try:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.05)
                except (OSError, ValueError):
                    ready = []
                if ready:
                    sys.stdin.readline()
                    print("\r    回车 -> 立即开始!                    ", flush=True)
                    return
            else:
                time.sleep(0.05)


def parse_starts(spec):
    """支持四种写法：
       A,B,C                       预置点（A-E），逗号分隔
       P1:250,180;P2:200,220       自定义点，分号分隔
       P1:250,180,P2:200,220       自定义点，逗号分隔（自动识别）
       250,180                     单个自定义点
    """
    spec = str(spec).strip()
    if not spec:
        return []
    if ":" not in spec and ";" not in spec:
        toks = [t.strip() for t in spec.split(",") if t.strip()]
        if toks and all(t.upper() in STARTS for t in toks):
            return [(t.upper(), STARTS[t.upper()]) for t in toks]
        if len(toks) == 2:                       # 单个 "x,y"
            x, y = float(toks[0]), float(toks[1])
            return [(f"({x:.0f},{y:.0f})", (int(x), int(y)))]
        vs = [float(v) for v in toks]            # "x1,y1,x2,y2,..."
        if len(vs) % 2 == 0:
            return [(f"({vs[i]:.0f},{vs[i+1]:.0f})", (int(vs[i]), int(vs[i+1])))
                    for i in range(0, len(vs), 2)]
        raise SystemExit(f"看不懂 --starts: {spec}")
    out = []
    for tok in re.split(r";|,(?=[^,;]+:)", spec):
        tok = tok.strip()
        if not tok:
            continue
        name, coords = tok.split(":", 1) if ":" in tok else (tok, tok)
        name = name.strip()
        if coords.strip().upper() in STARTS:
            out.append((name.upper(), STARTS[coords.strip().upper()]))
            continue
        xs = [v for v in coords.replace(" ", "").split(",") if v]
        if len(xs) != 2:
            raise SystemExit(
                f"看不懂起点: {tok}\n"
                f"   正确写法: --starts \"P1:216,147;P4:196,225\"  (多个点用分号)"
            )
        x, y = float(xs[0]), float(xs[1])
        out.append((name or f"({x:.0f},{y:.0f})", (int(x), int(y))))
    return out



def build_plan(steps, trials, order):
    if order == "rotating":
        return [(steps[(t + i) % len(steps)], t + 1) for t in range(trials)
                for i in range(len(steps))]
    return [(s, t + 1) for s in steps for t in range(trials)]


def show_plan(plan, steps, order):
    print("\n执行顺序：")
    if order == "grouped":
        for s in steps:
            idx = [k + 1 for k, (st, _) in enumerate(plan) if st == s]
            if idx:
                print(f"  {s:06d} : 第 {idx[0]}–{idx[-1]} 轮（{len(idx)} 次）")
    else:
        print("  " + "  ".join(f"{k+1}:{st:06d}" for k, (st, _) in enumerate(plan)))
    print(flush=True)


def main():
    global CKPT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="080000",
                    help="逗号分隔的 step 列表，例如 070000,080000,100000")
    ap.add_argument("--trials", type=int, default=5, help="每个 checkpoint 跑几次")
    ap.add_argument("--duration", type=float, default=20.0, help="单次试验最长秒数")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--n_exec", type=int, default=30)
    ap.add_argument("--trim_pause", dest="trim_pause", action="store_true", default=True,
                    help="执行前跳过每个 chunk 开头的静止段（示范开头那 ~30 帧停顿）")
    ap.add_argument("--no-trim_pause", dest="trim_pause", action="store_false")
    ap.add_argument("--trim_thresh", type=float, default=2.0,
                    help="相邻动作差多少度算动起来")
    ap.add_argument("--trim_max", type=int, default=60,
                    help="最多跳过多少帧，防止误伤")
    ap.add_argument("--place", type=float, nargs=2, default=list(DEFAULT_PLACE),
                    help="落点目标（overhead 像素），默认用示范实测均值")
    ap.add_argument("--out", default=None)
    ap.add_argument("--order", choices=["grouped", "rotating"], default="grouped",
                    help="grouped: 一个 checkpoint 连跑完再换下一个（默认，顺序直观）；"
                         "rotating: 每次试验轮换 checkpoint，抵消操作员疲劳带来的顺序偏差")
    ap.add_argument("--ckpt_root", default=str(CKPT_ROOT), help="checkpoint 根目录")
    ap.add_argument("--starts", default="A,B,C,D,E", help="每轮起点循环，如 A,C,E")
    ap.add_argument("--auto_verdict", action="store_true", default=False,
                    help="不询问人工判定，直接用规则判定（配合 --countdown 可无人值守）")
    ap.add_argument("--countdown", type=float, default=0.0,
                    help=">0 时倒计时自动开始；期间摆好按回车可立即开始（半无人值守）")
    ap.add_argument("--dry", action="store_true", help="不接硬件，只验证参数与判定")
    ap.add_argument("--log_joints", default=None,
                    help="把每 tick 的 state/指令写成 csv（按 ckpt_trial 自动分文件）")
    ap.add_argument("--save_frames", default=None,
                    help="把 overhead/wrist 帧存到这个目录（用于比对 P1 vs P4 的输入画面）")
    ap.add_argument("--save_every", type=int, default=30, help="每多少 tick 存一帧")
    ap.add_argument("--auto_retry", type=int, default=0,
                    help="方块在该次试验中一直没动时，自动回位重试的次数上限")
    ap.add_argument("--retry_after", type=float, default=7.0,
                    help="试了多少秒后开始判定是否该重试")
    ap.add_argument("--retry_move", type=float, default=20.0,
                    help="方块位移小于多少 px 视为没抓到")
    args = ap.parse_args()
    args.place = (float(args.place[0]), float(args.place[1]))
    CKPT_ROOT = Path(args.ckpt_root)
    starts = parse_starts(str(args.starts))
    if not starts:
        raise SystemExit("--starts 为空")
    print("checkpoint root:", CKPT_ROOT)
    print("start 循环:", [f"{n}{xy}" for n, xy in starts])
    steps = [int(s) for s in str(args.checkpoints).split(",") if s.strip()]

    out = Path(args.out) if args.out else Path(
        f"./results/{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)

    if args.dry:
        print("[dry] checkpoints:", steps, "trials:", args.trials,
              "duration:", args.duration, "place:", args.place)
        show_plan(build_plan(steps, args.trials, args.order), steps, args.order)

        def traj(points, hold=60):
            p = np.array(points, dtype=float)
            p = np.vstack([np.linspace(p[0], p[1], 150), np.tile(p[1], (hold, 1))])
            return [(i * 0.1, float(x), float(y)) for i, (x, y) in enumerate(p)]

        cases = {
            "成功（落到落点并停住）": traj([(240, 300), args.place]),
            "半路丢掉": traj([(240, 300), (280, 300)]),
            "完全没动": traj([(240, 300), (240, 300)]),
            "几乎没看到": [(0.0, 240.0, 300.0)],
        }
        for name, tr in cases.items():
            v, info = judge(tr, args.place, hz=10.0)
            d = info.get("dist")
            print(f"  [dry] {name:22s} -> {v:8s} moved={info.get('moved', 0):.0f} "
                  f"dist={-1 if d is None else d:.0f}")
        rows = [dict(checkpoint=s, trial=t + 1, verdict="DRY", verdict_auto="DRY",
                     moved=0, dist=0, still=0, arm_err=0, ticks=0)
                for s in steps for t in range(args.trials)]
        with open(out / "trials_dry.csv", "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=list(rows[0])).writeheader()
            csv.DictWriter(f, fieldnames=list(rows[0])).writerows(rows)
        print(f"[dry] 计划 {len(rows)} 次试验，CSV 写到 {out/'trials_dry.csv'}")
        return

    meta = dict(checkpoints=steps, trials=args.trials, duration=args.duration,
                fps=args.fps, n_exec=args.n_exec, task=args.task,
                place=list(args.place), ckpt_root=str(CKPT_ROOT),
                order=args.order, starts=str(args.starts),
                trim_pause=bool(args.trim_pause), trim_thresh=args.trim_thresh,
                auto_retry=args.auto_retry, auto_verdict=bool(args.auto_verdict),
                start_list=[[n, list(xy)] for n, xy in starts])
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                   encoding="utf-8")

    robot = build_robot(args.fps)
    for attempt in range(1, 4):
        try:
            robot.connect()
            break
        except Exception as exc:
            print(f"[connect] attempt {attempt}: {type(exc).__name__}: {exc}", flush=True)
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception:
                pass
            if attempt == 3:
                raise SystemExit("connect failed 3 times")
            time.sleep(1.0)
    links = {k: CameraLink(k, cam) for k, cam in robot.cameras.items()}
    names = list(robot.action_features)
    start_pose = read_pose_bus(robot, names)
    print("action order:", names)
    print("start pose:", np.round(start_pose, 1), flush=True)

    rows = []
    plan = build_plan(steps, args.trials, args.order)
    show_plan(plan, steps, args.order)

    pol = pre = post = None
    cur = None
    try:
        for k, (step, trial) in enumerate(plan, 1):
            if step != cur:
                pol, pre, post, cfg = load_policy(step)
                cur = step
                torch.cuda.empty_cache()
                print(f"\n===== checkpoint {step:06d} "
                      f"(chunk={getattr(cfg,'chunk_size',None)} n_exec={args.n_exec}) =====",
                      flush=True)
            print(f"\n---------------- [{k}/{len(plan)}] checkpoint {step:06d} "
                  f"· {trial}/{args.trials} ----------------", flush=True)
            sp_name, sp_xy = starts[(k - 1) % len(starts)]
            wait_place(sp_name, sp_xy, getattr(args, "countdown", 0.0))
            obs = read_observation(robot, links)
            rgb = obs.get("observation.images.overhead", obs.get("overhead"))
            c, area = cube_centroid(rgb)
            if c is None or area < 300:
                print("    !! 没看到橙色方块，先摆好再回车", flush=True)
                if getattr(args, "countdown", 0.0) > 0:
                    wait_place(sp_name, sp_xy, getattr(args, "countdown", 0.0))
                    obs = read_observation(robot, links)
                    rgb = obs.get("observation.images.overhead", obs.get("overhead"))
                    c, area = cube_centroid(rgb)
                else:
                    input("    ...")
            start_near_target = 0
            if c is not None and area >= 300:
                print(f"    起点 ({c[0]:.0f},{c[1]:.0f}) 面积 {area}", flush=True)
                _goal = getattr(args, "place", None)
                if _goal:
                    _dg = ((c[0] - _goal[0]) ** 2 + (c[1] - _goal[1]) ** 2) ** 0.5
                    if _dg < 70:
                        start_near_target = 1
                        print(f"    !! 起点距落点只有 {_dg:.0f}px，方块可能没复位"
                              f"（上一次成功后没挪回来）。本次照跑，CSV 会标 start_near_target=1",
                              flush=True)
                        if getattr(args, "countdown", 0.0) > 0:
                            print("       先把方块挪回起点槽位；挪好后按回车，"
                                  "否则这一轮会白跑", flush=True)
                            wait_place(sp_name, sp_xy, getattr(args, "countdown", 0.0))
                            obs = read_observation(robot, links)
                            rgb = obs.get("observation.images.overhead",
                                          obs.get("overhead"))
                            c2, a2 = cube_centroid(rgb)
                            if c2 is not None and a2 >= 300:
                                c, area = c2, a2
                                _dg2 = ((c[0] - _goal[0]) ** 2
                                        + (c[1] - _goal[1]) ** 2) ** 0.5
                                start_near_target = int(_dg2 < 70)
                                print(f"       重新测起点 ({c[0]:.0f},{c[1]:.0f}) "
                                      f"距落点 {_dg2:.0f}px", flush=True)
            else:
                print("    !! 仍然没看到方块，照常开跑（判据以实际位置为准）", flush=True)
            attempts = 0
            while True:
                attempts += 1
                park(robot, names, start_pose, seconds=1.5)
                args.retry_enabled = attempts <= getattr(args, "auto_retry", 0)
                if attempts > 1:
                    print(f"    -- 第 {attempts} 次尝试（上限 {1 + args.auto_retry}）--",
                          flush=True)
                t0 = time.perf_counter()
                try:
                    verdict, info, track = run_trial(
                        robot, links, names, pol, pre, post, args, start_pose, trial)
                    break
                except RetrySignal as _rs:
                    print(f"    [retry] 方块只动了 {_rs.span:.0f}px < "
                          f"{args.retry_move:.0f}px，回位重来", flush=True)
                    if attempts > getattr(args, "auto_retry", 0):
                        raise
            dur = time.perf_counter() - t0
            dpx = info.get("dist")
            msg = (f"    -> {verdict}  moved={info.get('moved', 0):.0f}px "
                   f"dist={-1 if dpx is None else dpx:.0f}px "
                   f"arm_err={info.get('arm_err', float('nan')):.1f}deg {dur:.1f}s")
            print(msg, flush=True)
            verdict_auto = verdict
            if getattr(args, "auto_verdict", False):
                ans = ""
            else:
                ans = input("    回车=接受，y=强制成功，n=强制失败: ").strip().lower()
            if ans == "y":
                verdict = "SUCCESS"
            elif ans == "n":
                verdict = "FAIL"
            if verdict != verdict_auto:
                print(f"    [override] 人工把 {verdict_auto} 改成 {verdict}；"
                      f"verdict_auto 列保留机器判定", flush=True)
            rows.append(dict(checkpoint=step, trial=trial, verdict=verdict,
                             verdict_auto=verdict_auto,
                             start_x=info.get("start", (0, 0))[0],
                             start_y=info.get("start", (0, 0))[1],
                             end_x=info.get("end", (0, 0))[0],
                             end_y=info.get("end", (0, 0))[1],
                             moved_px=round(info.get("moved", 0), 1),
                             dist_px=round(info.get("dist") or -1, 1),
                             still=int(bool(info.get("still"))),
                             start_near_target=start_near_target,
                             arm_err=round(info.get("arm_err", -1), 2),
                             ticks=info.get("ticks", 0), duration_s=round(dur, 1),
                             attempts=attempts, n_exec=args.n_exec))
            if getattr(args, "log_joints", None) and info.get("jlog"):
                import csv as _csv
                from pathlib import Path as _P
                _lp = _P(args.log_joints)
                _lp.parent.mkdir(parents=True, exist_ok=True)
                _lp = _lp.with_name(f"{_lp.stem}_{int(step):06d}_{trial}{_lp.suffix or '.csv'}")
                with open(_lp, "w", newline="") as _f:
                    _w = _csv.writer(_f)
                    _w.writerow(["tick"] + [f"state_{n}" for n in names]
                                + [f"cmd_{n}" for n in names])
                    _w.writerows(info["jlog"])
                print(f"    joints -> {_lp}", flush=True)
            with open(out / "trials.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    except KeyboardInterrupt:
        print("\n[interrupted] 已记录的结果仍会汇总")
    finally:
        try:
            park(robot, names, start_pose)
        except Exception:
            pass
        try:
            robot.bus.disconnect(disable_torque=True)
        except Exception:
            pass
        for link in links.values():
            try:
                link.cam.disconnect()
            except Exception:
                pass

    if rows:
        try:
            import eval_report
            eval_report.build_report(out, starts=starts, place=tuple(args.place))
        except Exception as exc:
            print(f"[report] eval_report 失败({type(exc).__name__}: {exc})，退回旧表",
                  flush=True)
            summary(out, rows, steps)


def summary(out, rows, steps):
    import collections
    a = collections.defaultdict(list)
    for r in rows:
        a[r["checkpoint"]].append(r["verdict"])
    lines = ["# ACT 评测汇总", "", f"落点目标: {DEFAULT_PLACE}", "",
             "| checkpoint | trials | SUCCESS | PARTIAL | FAIL | 成功率 |",
             "|---|---|---|---|---|---|"]
    for s in steps:
        v = a.get(s, [])
        if not v:
            continue
        n = len(v)
        succ = v.count("SUCCESS")
        lines.append(f"| {s:06d} | {n} | {succ} | {v.count('PARTIAL')} | "
                     f"{v.count('FAIL')} | {succ / n * 100:.0f}% |")
    txt = "\n".join(lines) + "\n"
    (out / "summary.md").write_text(txt, encoding="utf-8")
    (out / "trials.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print("\n" + txt, flush=True)
    print(f"结果目录: {out}")


if __name__ == "__main__":
    main()
