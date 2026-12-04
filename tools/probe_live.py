import sys as _release_sys
from pathlib import Path as _ReleasePath
_release_sys.path.insert(0, str(_ReleasePath(__file__).resolve().parents[1] / 'scripts'))
import numpy as np, torch
from pathlib import Path
from PIL import Image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

CKPT = "/home/overlume/so101/so101-act-real/models/act-output/act_v2/checkpoints/080000/pretrained_model"
ROOT = "/home/overlume/so101/so101-act-real/datasets/grab_orange_cube_v2"
OUT = Path("./")

cfg = PreTrainedConfig.from_pretrained(CKPT)
pol = ACTPolicy.from_pretrained(CKPT).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=CKPT)

live_state = np.array([-9.36, -106.95, 96.44, -100.97, 10.77, 2.23], dtype=np.float32)


def run(tag, state, oh, wr):
    batch = {"observation.state": torch.from_numpy(np.asarray(state, dtype=np.float32)).unsqueeze(0)}
    for key, arr in (("observation.images.overhead", oh), ("observation.images.wrist", wr)):
        batch[key] = arr
    batch["task"] = ["so101_grab_orange_cube_v2"]
    b = pre(batch)
    with torch.no_grad():
        chunk = pol.predict_action_chunk(b)
        act = post(chunk)[0].float().cpu().numpy()
    print(tag)
    print("  state :", np.round(np.asarray(state), 1))
    print("  cmd[0]:", np.round(act[0], 1))
    print("  cmd[20]:", np.round(act[20], 1))
    print("  cmd[-1]:", np.round(act[-1], 1))
    print("  motion over chunk:", np.round(np.abs(act - act[0]).max(0), 1))
    print()


def png(path):
    a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)


run("LIVE images + LIVE state", live_state, png(OUT / "live_overhead.png"), png(OUT / "live_wrist.png"))

ds = LeRobotDataset("overlume/grab_orange_cube_v2", root=ROOT)
for idx in (0, 1200):
    it = ds[idx]
    run(f"DS idx {idx} images + LIVE state", live_state,
        it["observation.images.overhead"].unsqueeze(0), it["observation.images.wrist"].unsqueeze(0))
    run(f"DS idx {idx} images + DS state", it["observation.state"].numpy(),
        it["observation.images.overhead"].unsqueeze(0), it["observation.images.wrist"].unsqueeze(0))