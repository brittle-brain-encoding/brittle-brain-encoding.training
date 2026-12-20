"""Check that a cluster environment can train PPO, before a long job relies on it.

Run from the repository root: `python slurm/check_env.py [--cuda]`. Imports
stable-retro (as `retro`, the name the code uses), cv2 and torch; steps the Super
Mario Bros integration of source_data/mario.stimuli once; runs one PPO forward
pass. With --cuda, fails unless torch sees a GPU and runs the pass on it.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import retro
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository root

from analysis.config import load  # noqa: E402 (after the path is set)
from analysis.models import PPO  # noqa: E402
from analysis.ppo.env import create_train_env  # noqa: E402

INTEGRATION = Path("source_data/mario.stimuli")


def main(cuda):
    print(f"retro {retro.__version__.strip()}, cv2 {cv2.__version__}, torch {torch.__version__}, "
          f"numpy {np.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    if cuda and not torch.cuda.is_available():
        sys.exit("❌ --cuda given but torch sees no GPU")

    no_op_presses = np.zeros((5, 9), dtype=np.int8)  # 9 NES buttons, none pressed
    env = create_train_env("w1l1", INTEGRATION.resolve(), no_op_presses)
    state = env.reset()
    state, reward, done, info = env.step(0)
    print(f"emulator: state {np.shape(state)}, reward {reward}, "
          f"x_posHi {info['player_x_posHi']}")
    env.env.close()

    device = "cuda" if cuda else "cpu"
    model = PPO(**load("ppo").model.params).to(device)
    logits, value = model(torch.zeros(1, 4, 84, 84, device=device))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"PPO ({n_params} parameters) on {device}: logits {tuple(logits.shape)}, "
          f"value {tuple(value.shape)}")
    print("✅ environment ready")


if __name__ == "__main__":
    main(cuda="--cuda" in sys.argv[1:])
