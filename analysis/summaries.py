"""Small tables committed to output_data/: what the encoding component and the
article read about training, without the checkpoints themselves."""

import hashlib
import pickle
from pathlib import Path

import pandas as pd


def ppo_loss(loss_log, out_path):
    """Mean PPO losses per episode (loss_log.csv has one row per minibatch)."""
    log = pd.read_csv(loss_log)
    summary = log.drop(columns=["epoch", "batch"]).groupby("episode").mean().reset_index()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, sep="\t", index=False, float_format="%.6g")


def _sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_manifest(models_dir, out_path):
    """One row per checkpoint under models_dir: model, subject, path, bytes, sha256.

    The PPO resume state is a working file, not a published checkpoint: left out.
    """
    from analysis.ppo.resume import RESUME_NAME

    models_dir = Path(models_dir)
    rows = []
    for path in sorted(list(models_dir.rglob("*.pt")) + list(models_dir.rglob("*.ckpt"))):
        if path.name == RESUME_NAME:
            continue
        rel = path.relative_to(models_dir)
        subject = next((p for p in rel.parts if p.startswith("sub-")), "")
        rows.append({"model": rel.parts[0], "subject": subject, "path": str(rel),
                     "bytes": path.stat().st_size, "sha256": _sha256(path)})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["model", "subject", "path", "bytes", "sha256"]).to_csv(
        out_path, sep="\t", index=False)
    print(f"✅ {len(rows)} checkpoints listed in {out_path}")


def _free_play(eval_dir):
    """Rows of max horizontal distance per life, from generated_score_per_life_*.pkl."""
    rows = []
    for path in sorted(Path(eval_dir).glob("generated_score_per_life_Level*.pkl")):
        level = path.stem.split("_")[-1]
        for game, lives in enumerate(pickle.load(open(path, "rb"))):
            for life, score in enumerate(lives):
                rows.append({"level": level, "game": game, "life": life,
                             "max_x": score["max_x"], "died": score["died"]})
    return rows


def behaviour_tables(eval_root, out_dir):
    """Gather every evaluated checkpoint into tidy tables in out_dir:

    - `similarity.tsv`: model, subject, checkpoint, split, run, button, accuracy, f1;
    - `free_play.tsv`: model, subject, checkpoint, level, game, life, max_x, died.
    """
    eval_root, out_dir = Path(eval_root), Path(out_dir)
    sim, play = [], []
    for model in ("ppo", "imitation"):
        for eval_dir in sorted((eval_root / model).glob("**/")):
            if not list(eval_dir.glob("*_sub_similarity.csv")):
                continue
            rel = eval_dir.relative_to(eval_root / model).parts
            subject = rel[0] if rel[0].startswith("sub-") else ""
            meta = {"model": model, "checkpoint": rel[-1]}
            for split in ("validation", "test", "ood"):
                table = pd.read_csv(eval_dir / f"{split}_sub_similarity.csv", index_col=0)
                if "subject" not in table:
                    table["subject"] = subject
                sim.append(table.assign(split=split, **meta))
            play += [{**meta, "subject": subject, **r} for r in _free_play(eval_dir)]
    out_dir.mkdir(parents=True, exist_ok=True)
    if sim:
        cols = ["model", "subject", "checkpoint", "split", "run", "button", "accuracy", "f1"]
        pd.concat(sim)[cols].to_csv(out_dir / "similarity.tsv", sep="\t", index=False,
                                    float_format="%.6g")
    pd.DataFrame(play, columns=["model", "subject", "checkpoint", "level", "game", "life",
                                "max_x", "died"]).to_csv(out_dir / "free_play.tsv", sep="\t",
                                                         index=False)
