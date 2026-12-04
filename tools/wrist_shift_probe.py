import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
"""离线探针：同一状态/同一 overhead，只把腕部图换成现场新相机的图，看 ACT 的动作预测变多少。

做法
  1. 从数据集中挑出与"当前腕部位姿"最近的 k 帧；
  2. 对每帧跑两次策略：腕部=数据集原图 vs 腕部=现场图；
  3. 报告两版预测的差异、以及各自相对数据集记录动作的误差。

用法
  PYTHONPATH=. python tools/wrist_shift_probe.py \
      --ckpt_root .../act-output/act_v4/checkpoints --step 020000 \
      --live-png scene_checks/wrist_cam_check_live.png --pose "-106.3,96.2,-100.6,2.2,3.3,5.6"
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v3"
TASK = "so101_grab_orange_cube_v2"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def to_batch(state, overhead, wrist, task):
    def img_t(a):
        t = torch.from_numpy(np.ascontiguousarray(a)).float()
        if float(t.max()) > 1.5:
            t = t.div(255.0)
        if t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        return t.unsqueeze(0)

    return {
        "observation.state": torch.as_tensor(state, dtype=torch.float32).unsqueeze(0),
        "observation.images.overhead": img_t(overhead),
        "observation.images.wrist": img_t(wrist),
        "task": [task],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_root", default="/home/overlume/so101/so101-act-real/"
                                            "models/act-output/act_v4/checkpoints")
    ap.add_argument("--step", default="020000")
    ap.add_argument("--live-png", default="scene_checks/wrist_cam_check_live.png")
    ap.add_argument("--pose", default=None,
                    help="6 维关节角，逗号分隔；缺省用最近一帧数据集起点位姿")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--steps", type=int, default=10, help="比较 action chunk 的前多少步")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ckpt = Path(args.ckpt_root) / args.step / "pretrained_model"
    print(f"策略: {ckpt}", flush=True)
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    policy = ACTPolicy.from_pretrained(ckpt)
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(ckpt))

    ds = LeRobotDataset("overlume/grab_orange_cube_v3", root=ROOT)
    states = np.asarray(ds.hf_dataset["observation.state"], dtype=np.float64)
    print(f"数据集帧数 {len(states)}", flush=True)

    if args.pose:
        pose = np.array([float(x) for x in args.pose.split(",")], dtype=np.float64)
    else:
        pose = states[0][: states.shape[1]]
        print("!! 未给 --pose，退化为第 0 帧位姿", flush=True)
    if pose.shape[0] != states.shape[1]:
        raise SystemExit(f"--pose 维数 {pose.shape[0]} 与数据集 {states.shape[1]} 不符")

    d = np.linalg.norm(states - pose, axis=1)
    order = np.argsort(d)[: args.k]
    print(f"位姿最近的 {args.k} 帧：最近 {d[order[0]]:.1f}°  最远 {d[order[-1]]:.1f}°",
          flush=True)

    live = cv2.imread(args.live_png)
    if live is None:
        raise SystemExit(f"读不到 {args.live_png}")
    live_rgb = cv2.cvtColor(live, cv2.COLOR_BGR2RGB)

    preds_ref, preds_live, gts, dstate = [], [], [], []
    for n, idx in enumerate(order):
        item = ds[int(idx)]
        oh = item["observation.images.overhead"].numpy()
        wr = item["observation.images.wrist"].numpy()
        st = item["observation.state"].numpy()
        gt = item["action"].numpy()
        # item 里是 CHW float(0..1)，转回 HWC uint8 只是为了喂统一的 to_batch
        oh_u8 = (oh.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        wr_u8 = (wr.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
        lv = live_rgb
        if lv.shape[:2] != wr_u8.shape[:2]:
            lv = cv2.resize(lv, (wr_u8.shape[1], wr_u8.shape[0]))
        outs = []
        for wrist in (wr_u8, lv):
            b = pre(to_batch(st, oh_u8, wrist, TASK))
            b = {k: (v.to(args.device) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.no_grad():
                chunk = policy.predict_action_chunk(b)
                act = post(chunk)
            outs.append(act[0].float().cpu().numpy()[: args.steps])
        preds_ref.append(outs[0])
        preds_live.append(outs[1])
        gts.append(gt)
        dstate.append(d[idx])
        diff = np.abs(outs[0] - outs[1]).mean()
        print(f"  [{n + 1}/{args.k}] idx {int(idx):6d} 位姿差 {d[idx]:5.1f}°  "
              f"腕部换图后动作差 {diff:5.2f}°", flush=True)

    A = np.stack(preds_ref)
    B = np.stack(preds_live)
    G = np.stack(gts)
    print("")
    print("=== 汇总（单位：度） ===")
    print(f"整段动作差 |A-B|: 均值 {np.abs(A - B).mean():.2f}  中位 {np.median(np.abs(A - B)):.2f}  "
          f"p90 {np.percentile(np.abs(A - B), 90):.2f}  最大 {np.abs(A - B).max():.2f}")
    print("逐关节平均动作差:")
    per_j = np.abs(A - B).mean(axis=(0, 1))
    for n_, v in zip(NAMES, per_j):
        print(f"  {n_:12s} {v:6.2f}")
    # 相对数据集记录动作（第一步）的误差
    e_ref = np.abs(A[:, 0, :] - G).mean(axis=1)
    e_live = np.abs(B[:, 0, :] - G).mean(axis=1)
    print("")
    print(f"对数据集动作的误差（chunk 第 0 步）: 原腕部 {e_ref.mean():5.2f}  "
          f"换新相机 {e_live.mean():5.2f}  变化 {e_live.mean() - e_ref.mean():+.2f}")
    better = int((e_live < e_ref).sum())
    print(f"  逐帧：换图后误差更小 {better}/{len(e_ref)} 帧")
    # 预测本身在帧间的离散度，作参照
    print(f"参照：不同帧之间预测的离散度（标准差）{A.std(axis=0).mean():.2f}°；"
          f"同一帧换图造成的差 {np.abs(A - B).mean():.2f}°")


if __name__ == "__main__":
    sys.exit(main())
