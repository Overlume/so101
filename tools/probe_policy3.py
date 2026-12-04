import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import torch, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

CKPT = "/home/overlume/so101/so101-act-real/models/act-output/act_v2/checkpoints/080000/pretrained_model"
ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"

cfg = PreTrainedConfig.from_pretrained(CKPT)
policy = ACTPolicy.from_pretrained(CKPT)
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT)
policy.eval(); policy.to("cuda")
ds = LeRobotDataset("overlume/grab_orange_cube_v2", root=ROOT)

for idx in [0, 1200, 3000, 12000, 40000]:
    item = ds[idx]
    batch = {
        "observation.state": item["observation.state"].unsqueeze(0),
        "observation.images.overhead": item["observation.images.overhead"].unsqueeze(0),
        "observation.images.wrist": item["observation.images.wrist"].unsqueeze(0),
        "task": [item["task"]],
    }
    batch = pre(batch)
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch)
    with torch.no_grad():
        canon = post(chunk)
    c = chunk[0].float().cpu().numpy()
    u = canon[0].float().cpu().numpy()
    gt = item["action"].numpy()
    print("idx", idx, "ep", int(item["episode_index"]))
    print("  state      :", np.round(item["observation.state"].numpy(), 1))
    print("  gt act     :", np.round(gt, 1))
    print("  raw chunk[0]:", np.round(c[0], 2))
    print("  post   [0] :", np.round(u[0], 1))
    print("  post   [5] :", np.round(u[5], 1))
    print("  |post0-gt| :", np.round(np.abs(u[0] - gt), 1))
    print("  post std   :", np.round(u.std(0), 1))
    print()