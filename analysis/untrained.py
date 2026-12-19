"""The Untrained model: the shared architecture at a seeded random initialization.

ppo_study loaded `models/untrained_model.pt`, a pickled full model that no script
builds, so its class and seed are unknown. Here it is a `PPO` (its `base` holds the
layers the encoding reads) initialized under torch seed 0, saved as a state dict
(load with `PPO(n_in=4, n_actions=12).load_state_dict(...)`). Raised with the
author (handbook, open questions).
"""

from pathlib import Path

import torch

from analysis.models import PPO

SEED = 0


def make(out_path, seed=SEED):
    torch.manual_seed(seed)
    model = PPO(n_in=4, n_actions=12)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"✅ Untrained model (seed {seed}) → {out_path}")
