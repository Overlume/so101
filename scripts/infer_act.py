import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.cameras.configs import ColorMode
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

import cv2

import scene_overlap as so
from robust_io import CameraLink, read_observation, read_pose_bus, send_goal

CKPT_ROOT = "/home/overlume/so101/so101-act-real/models/act-output/act_v5/checkpoints"
DEFAULT_STEP = "002500"
GRIP_CLOSED_DEG = 35.0    # 夹爪指令低于此值 = 已闭合（空载 ~2°，夹住方块 ~22°）
MIN_CUBE_AREA = 300
CALIB = "/home/overlume/.cache/huggingface/lerobot/calibration/robots/so_follower"
TASK = "so101_grab_orange_cube_v2"


def build_robot(fps):
    return SO101Follower(SO101FollowerConfig(
        port="/dev/so101_follower", id="so_follower", calibration_dir=Path(CALIB),
        cameras={
            "overhead": OpenCVCameraConfig(index_or_path="/dev/so101_overhead", fps=int(fps),
                                           width=640, height=480, color_mode=ColorMode.RGB,
                                           fourcc="MJPG"),
            "wrist": OpenCVCameraConfig(index_or_path="/dev/so101_wrist", fps=int(fps),
                                        width=640, height=480, color_mode=ColorMode.RGB,
                                        fourcc="MJPG"),
        }))


def cube_centroid(rgb):
    """overhead 的 RGB 帧 -> 橙色方块中心与面积（与 eval_bench 同一套判据）。"""
    if rgb is None:
        return None, 0
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(a * (255.0 if a.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    bgr = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR)
    _, c, area, _ = so.cube_info(bgr)
    return (None if c is None else (float(c[0]), float(c[1]))), int(area)


def read_pose(robot, names):
    # 只读总线，不碰相机：相机掉线时 park() 照样能把机械臂送回起点
    return read_pose_bus(robot, names)


def park(robot, names, target, seconds=None, hz=60):
    """线性插值回 target。seconds=None 时按角度差定 1.5~6 s，跑飞后不会以 60°/s 扫回。"""
    try:
        cur = read_pose(robot, names)
    except Exception as exc:
        print("park: cannot read pose (%s); leaving as is" % exc, flush=True)
        return False
    if seconds is None:
        gap = float(np.abs(np.asarray(target, dtype=np.float32) - cur).max())
        seconds = max(1.5, min(6.0, gap / 45.0))
    n = max(1, int(seconds * hz))
    tgt = np.asarray(target, dtype=np.float32)
    for i in range(1, n + 1):
        p = cur + (tgt - cur) * (i / n)
        goal = {names[j]: float(p[j]) for j in range(len(names))}
        # 串口偶发 timeout（USB 抖动）：单步失败重试一次，别把整个 park 打断在半路
        for k in range(2):
            try:
                send_goal(robot, goal)
                break
            except Exception as exc:
                if k:
                    print("park: 写总线连续失败(%s)，停在第 %d/%d 步" % (exc, i, n), flush=True)
                    return False
                time.sleep(0.05)
        time.sleep(1.0 / hz)
    time.sleep(0.3)
    try:
        print("parked at:", np.round(read_pose(robot, names), 1), flush=True)
    except Exception:
        pass
    return True


def detect_failure(now, t_attempt, span, grip_cmd, grip_closed_at, last_span, n_infer, args):
    """多信号失败判定。返回 (fail, why, grip_closed_at)。

    信号 1：夹爪已闭合（<35°）持续 fail_grip_wait 秒，方块却几乎没动 -> 抓空/滑脱
    信号 2：整轮超过 retry_after 秒，方块仍几乎没动 -> 兜底超时
    抑制：策略自身输出几乎静止（last_span<5°）时不判失败 —— 那是"无需动作"，
          典型场景是方块已经摆在落点上。
    """
    if grip_cmd < GRIP_CLOSED_DEG:
        if grip_closed_at is None:
            grip_closed_at = now
    else:
        grip_closed_at = None

    if n_infer >= 1 and last_span < 5.0:
        return False, "idle", grip_closed_at

    if (grip_closed_at is not None
            and (now - grip_closed_at) >= args.fail_grip_wait
            and span < args.fail_cube_move):
        return True, f"夹爪闭合 {now - grip_closed_at:.1f}s 方块仅动 {span:.0f}px", grip_closed_at
    if (now - t_attempt) >= args.retry_after and span < args.retry_move:
        return True, f"{args.retry_after:.0f}s 超时(方块仅动 {span:.0f}px)", grip_closed_at
    return False, "", grip_closed_at


def do_recovery(robot, names, start_pose, stage, args):
    """分级恢复。stage 1=半退，2=全退，>=3=全退+方位偏移。都只动机械臂，不要求重新摆方块。"""
    cur = read_pose(robot, names)
    if stage <= 1:
        frac = 0.5 if stage == 1 else 1.0
        tgt = cur + (np.asarray(start_pose, dtype=np.float32) - cur) * frac
        print(f"  [recover L1] 退回 {int(frac * 100)}% 起始位姿，重开夹爪再试", flush=True)
        park(robot, names, tgt, seconds=1.5)
    else:
        tgt = np.asarray(start_pose, dtype=np.float32).copy()
        if stage >= 3:
            tgt[0] += args.nudge_pan
            print(f"  [recover L2] 全退回起点 + 方位偏移 {args.nudge_pan:+.0f}°", flush=True)
        else:
            print("  [recover L0] 全退回起始位姿", flush=True)
        park(robot, names, tgt, seconds=2.0)

    try:   # 张开夹爪，给下一次抓取留出开口
        d = {names[i]: float(tgt[i]) for i in range(len(names) - 1)}
        d[names[-1]] = 60.0
        for _ in range(12):
            robot.send_action(d)
            time.sleep(0.01)
    except Exception as exc:
        print(f"  [recover] 开夹爪失败 {type(exc).__name__}: {exc}", flush=True)


def resolve_policy(ckpt_root, step, policy):
    """--policy 优先；否则 ckpt_root/<step>/pretrained_model。找不到就列出可选 stage。"""
    if policy:
        return Path(policy)
    root = Path(ckpt_root)
    name = str(step).strip()
    if name.isdigit():
        name = f"{int(name):06d}"
    cand = root / name / "pretrained_model"
    if (cand / "config.json").exists():
        return cand
    avail = []
    if root.exists():
        avail = sorted(d.name for d in root.iterdir()
                       if (d / "pretrained_model" / "config.json").exists())
    raise SystemExit(f"找不到 checkpoint：{cand}\n可用的 stage：{', '.join(avail) or '(无)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_root", default=CKPT_ROOT,
                    help="checkpoints 根目录")
    ap.add_argument("--step", default=DEFAULT_STEP,
                    help="选哪个训练阶段：002500 / 005000 / 010000 / last（默认 %s）" % DEFAULT_STEP)
    ap.add_argument("--policy", default=None,
                    help="直接给 pretrained_model 路径，覆盖 --step")
    # None = 不设时限，一直跑到 Ctrl+C 为止；给个正数则跑完自动停
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--print_every", type=int, default=5)
    # 0 = 不限幅（与 lerobot-rollout 一致）。20.0 会在快速伸展段持续饱和，
    # 机械臂一直落后 20 度、观测与规划脱节 —— rollout 比本脚本好正是差在这里。
    ap.add_argument("--max_rel", type=float, default=0.0)
    ap.add_argument("--limit_rel", type=float, default=90.0,
                    help="硬安全阀：单步指令相对实测位姿的最大偏移（度），0=关闭。正常动作远小于它，只在策略跑飞时生效")
    ap.add_argument("--n_exec", type=int, default=30,
                    help="每个 chunk 执行多少步（30 = eval_bench 实测最佳）")
    ap.add_argument("--trim_pause", dest="trim_pause", action="store_true", default=True,
                    help="跳过每个 chunk 开头的静止段（示范开头约 30~53 帧）")
    ap.add_argument("--no-trim_pause", dest="trim_pause", action="store_false")
    ap.add_argument("--trim_thresh", type=float, default=2.0,
                    help="相邻动作差多少度算动起来")
    ap.add_argument("--trim_max", type=int, default=60, help="最多跳过多少帧（实测 37~53）")
    ap.add_argument("--auto_retry", type=int, default=2,
                    help="起手抓不到就回位重试的次数上限（0=关闭）")
    ap.add_argument("--retry_after", type=float, default=18.0,
                    help="兜底超时：整轮跑这么多秒方块还没动就判定失败"
                         "（抓取前方块位移恒为 0，成功回合全程 10~15 s，别低于 18）")
    ap.add_argument("--retry_move", type=float, default=20.0,
                    help="方块位移小于多少 px 视为没抓到")
    ap.add_argument("--fail_grip_wait", type=float, default=2.0,
                    help="夹爪空闭合后等多久判定抓空（秒）")
    ap.add_argument("--fail_cube_move", type=float, default=10.0,
                    help="夹爪空闭合时方块位移小于多少 px 视为抓空")
    ap.add_argument("--nudge_pan", type=float, default=6.0,
                    help="第三次恢复时 shoulder_pan 的偏移角度")
    ap.add_argument("--selftest", action="store_true", default=False,
                    help="起手做 pan +5° 的通讯/动作自检。会移动机械臂，方块已摆好时保持默认关闭")
    ap.add_argument("--no_selftest", dest="selftest", action="store_false")
    args = ap.parse_args()
    args.policy = str(resolve_policy(args.ckpt_root, args.step, args.policy))
    print(f"stage: {args.step}  ->  {args.policy}", flush=True)

    cfg = PreTrainedConfig.from_pretrained(args.policy)
    policy = ACTPolicy.from_pretrained(args.policy)
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=args.policy)
    print(f"policy chunk={getattr(cfg, 'chunk_size', None)} exec_per_chunk={args.n_exec}", flush=True)

    robot = build_robot(args.fps)
    for attempt in range(1, 4):
        try:
            robot.connect()
            break
        except Exception as exc:
            print(f"[connect] attempt {attempt} failed: {type(exc).__name__}: {exc}", flush=True)
            try:
                robot.bus.disconnect(disable_torque=False)  # keep the arm holding its pose
            except Exception:
                pass
            if attempt == 3:
                raise SystemExit(f"could not connect after 3 tries: {exc}")
            time.sleep(1.0)
    links = {k: CameraLink(k, cam) for k, cam in robot.cameras.items()}
    names = list(robot.action_features)
    print("action order:", names, flush=True)

    start_pose = read_pose(robot, names)
    print("start pose:", np.round(start_pose, 1), flush=True)

    if args.selftest:
        probe = start_pose.copy()
        probe[0] += 5.0
        for _ in range(20):
            robot.send_action({names[i]: float(probe[i]) for i in range(len(names))})
            time.sleep(0.02)
        time.sleep(0.5)
        d = read_pose(robot, names) - start_pose
        print("selftest delta:", np.round(d, 2), flush=True)
        print("selftest OK" if abs(d[0]) >= 1.0 else "!!! SELFTEST FAILED", flush=True)
        park(robot, names, start_pose, seconds=1.0)

    dt = 1.0 / args.fps
    loop = time.perf_counter()
    last_step = loop
    n_tick = 0
    n_infer = 0
    queue = []
    history = []
    t_end = None if args.duration is None else time.perf_counter() + args.duration
    attempt = 1
    cube_start = None
    t_attempt = None
    retry_warned = False
    grip_closed_at = None
    prev_grip = 60.0          # 上一 tick 发出的夹爪指令
    stage = 0                 # 已做过的恢复等级
    last_span = 0.0   # 最近一次 chunk 的首尾差：太小说明策略本来就不想动
    try:
        while t_end is None or time.perf_counter() < t_end:
            obs = read_observation(robot, links)
            now = time.perf_counter()
            # 相机重连会把整个循环堵住十几秒。若按原节拍"追帧", 12s 的动作会被压进 3s
            # 一次性灌给机械臂 —— 现场表现就是剧烈抖动。这里直接重置时间基准并丢弃陈旧队列。
            # 阈值 1.0s：正常推理抖动(单步 0.1~0.4s)不该算停顿，只有真的堵住(相机掉线)才触发。
            if now - last_step > 1.0:
                print(f"[stall] {now - last_step:5.1f}s without a step -> rebase clock, "
                      f"drop stale chunk", flush=True)
                loop = now - n_tick * dt
                queue.clear()
            last_step = now
            state = np.array([float(obs[k]) for k in names], dtype=np.float32)
            history.append(state.copy())

            # ---------------- 失败检测 + 分级恢复 ----------------
            if args.auto_retry > 0:
                _rgb = obs.get("observation.images.overhead", obs.get("overhead"))
                _c, _area = cube_centroid(_rgb)
                if _c is not None and _area >= MIN_CUBE_AREA:
                    if cube_start is None:
                        cube_start, t_attempt, grip_closed_at = _c, now, None
                        print(f"  [watch] 方块起点 ({_c[0]:.0f},{_c[1]:.0f})", flush=True)
                    elif (now - t_attempt) >= 2.0:
                        _span = float(np.hypot(_c[0] - cube_start[0], _c[1] - cube_start[1]))
                        if _span > 30.0 and (attempt > 1 or stage > 0):
                            print(f"  [recover] 方块已移动 {_span:.0f}px（抓住成功），恢复预算重置", flush=True)
                            attempt, stage = 1, 0
                        _fail, _why, grip_closed_at = detect_failure(
                            now, t_attempt, _span, prev_grip, grip_closed_at, last_span,
                            n_infer, args)
                        if _why == "idle":
                            if not retry_warned:
                                retry_warned = True
                                print(f"  [idle] 策略输出几乎静止 span={last_span:.1f}°，"
                                      f"判定为“无需动作”，不做恢复", flush=True)
                            t_attempt = now        # 只重置计时，保留 cube_start
                        elif _fail:
                            n_try = attempt + 1
                            if n_try > 1 + args.auto_retry:
                                if not retry_warned:
                                    retry_warned = True
                                    print(f"  [recover] 已用尽 {args.auto_retry} 次恢复，继续运行",
                                          flush=True)
                                cube_start, t_attempt, grip_closed_at = None, None, None
                            else:
                                print(f"  [fail] {_why} -> 第 {n_try} 次尝试"
                                      f"（上限 {1 + args.auto_retry}）", flush=True)
                                stage += 1
                                attempt = n_try
                                do_recovery(robot, names, start_pose, stage, args)
                                prev_grip = 60.0  # 恢复末尾把夹爪开到了 60°，同步避免下 tick 误判闭合
                                cube_start, t_attempt, grip_closed_at = None, None, None
                                loop = time.perf_counter() - n_tick * dt
                                last_step = time.perf_counter()
                                queue.clear()
                                continue

            if not queue:
                batch = {"observation.state": torch.from_numpy(state).unsqueeze(0)}
                for cam in ("overhead", "wrist"):
                    key = f"observation.images.{cam}"
                    img = None
                    for cand in (key, cam):
                        if cand in obs:
                            img = obs[cand]
                            break
                    if img is None:
                        raise KeyError(f"no image for {cam}; keys={sorted(obs.keys())}")
                    t = torch.from_numpy(np.ascontiguousarray(img))
                    if t.dtype == torch.uint8:
                        t = t.float().div(255.0)
                    else:  # float 相机仍是 0..255 时的兜底
                        t = t.float()
                        if float(t.max()) > 1.5:
                            t = t.div(255.0)
                    if t.shape[0] != 3:
                        t = t.permute(2, 0, 1)
                    batch[key] = t.unsqueeze(0)
                batch["task"] = [args.task]
                batch = pre(batch)
                with torch.no_grad():
                    chunk = policy.predict_action_chunk(batch)
                    act = post(chunk)
                n_infer += 1
                chunk_np = act[0].float().cpu().numpy()
                span = np.abs(chunk_np[-1] - chunk_np[0]).max()
                last_span = float(span)
                dead = 0
                for a in chunk_np:
                    if np.abs(a - chunk_np[0]).max() < 1.0:
                        dead += 1
                    else:
                        break
                print(f"  [chunk] span={span:6.1f} deg static_prefix={dead:3d} "
                      f"end={np.round(chunk_np[-1], 1)}", flush=True)
                _start = 0
                if args.trim_pause and span >= 5.0 and chunk_np.shape[0] > 1:
                    _dev = np.abs(chunk_np - chunk_np[0]).max(axis=1)
                    _mv = np.where(_dev > args.trim_thresh)[0]
                    if len(_mv):
                        _start = int(min(_mv[0], args.trim_max))
                if _start:
                    print(f"  [trim] 跳过开头 {_start} 帧静止段", flush=True)
                queue = [np.asarray(a, dtype=np.float32)
                         for a in chunk_np[_start:_start + args.n_exec]]

            target = queue.pop(0)
            if args.max_rel > 0:
                target = np.clip(target, state - args.max_rel, state + args.max_rel)
            if args.limit_rel > 0:
                target = np.clip(target, state - args.limit_rel, state + args.limit_rel)
            robot.send_action({names[i]: float(target[i]) for i in range(len(names))})
            prev_grip = float(target[-1])

            n_tick += 1
            if n_tick % args.print_every == 0:
                err = np.abs(target - state)
                print(f"tick {n_tick:4d} infer {n_infer:3d} state {np.round(state, 1)} "
                      f"cmd {np.round(target, 1)} d {np.round(err, 1)} max {err.max():.2f}",
                      flush=True)

            sleep = loop + n_tick * dt - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
    except BaseException as exc:
        print(f"ABORT: {type(exc).__name__}: {exc}", flush=True)
    finally:
        print("returning to start pose...", flush=True)
        # 收尾阶段屏蔽二次 Ctrl+C：否则中断会打断 park, 机械臂停在半路且扭矩不释放
        try:
            ok = park(robot, names, start_pose)
        except KeyboardInterrupt:
            print("park interrupted, forcing torque release", flush=True)
            ok = False
        except Exception as exc:   # 串口超时等：照样往下走，至少把扭矩释放掉
            print("park failed: %s: %s" % (type(exc).__name__, exc), flush=True)
            ok = False
        # 直接断总线：相机坏掉时 robot.disconnect() 会被 is_connected 拦下，扭矩会一直留着
        try:
            robot.bus.disconnect(disable_torque=True)
        except Exception as exc:
            print(f"bus disconnect failed: {type(exc).__name__}: {exc}", flush=True)
        for link in links.values():
            try:
                link.cam.disconnect()
            except Exception:
                pass
        print("arm released at start pose" if ok else "arm released (park incomplete)", flush=True)

    if history:
        h = np.array(history)
        print("--- travel per joint ---", flush=True)
        for i, k in enumerate(names):
            print(f"  {k:22s} {h[:, i].min():8.2f} .. {h[:, i].max():8.2f}  "
                  f"travel {h[:, i].max() - h[:, i].min():7.2f}", flush=True)
    print(f"ticks={n_tick} inferences={n_infer}", flush=True)


if __name__ == "__main__":
    main()