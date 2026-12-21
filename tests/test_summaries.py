"""The published checkpoint manifest lists checkpoints, not the PPO resume state."""

import pandas as pd

from analysis.ppo.resume import RESUME_NAME
from analysis.summaries import checkpoint_manifest


def test_manifest_leaves_out_the_resume_state(tmp_path):
    models = tmp_path / "models"
    (models / "ppo" / "checkpoints").mkdir(parents=True)
    for rel in ["ppo/checkpoints/ppo_mario_ep-100.pt", "ppo/ppo_mario.pt",
                f"ppo/{RESUME_NAME}"]:
        (models / rel).write_bytes(b"weights")
    checkpoint_manifest(models, tmp_path / "checkpoints.tsv")
    paths = pd.read_csv(tmp_path / "checkpoints.tsv", sep="\t")["path"].tolist()
    assert paths == ["ppo/checkpoints/ppo_mario_ep-100.pt", "ppo/ppo_mario.pt"]
