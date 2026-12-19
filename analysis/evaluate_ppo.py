"""Behaviour evaluation of the PPO model: ppo_study's scripts/evaluate_ppo.py at
bf6acb9, with Hydra replaced by explicit arguments (config: conf/evaluate.yaml).
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import retro
import torch
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from analysis.datasets.splitting import CATEGORIES
from analysis.models import PPO
from analysis.ppo.emulation import add_unused_buttons, make_emulator, save_score
from analysis.ppo.env import complex_movement_to_button_presses, preprocess_frames
from analysis.ppo.evaluation import BUTTON_NAMES, get_predictions_and_targets, save_video

SUBJECTS_LIST = ("sub-01", "sub-02", "sub-03", "sub-05", "sub-06")


def f1_acc(data_path, run, model, batch_size, device):
    data_file = h5py.File(data_path, "r")
    preds, targets = get_predictions_and_targets(
        data_file, [run], model, batch_size, device
    )
    preds = np.array([complex_movement_to_button_presses(np.argmax(p)) for p in preds])
    f1 = [
        f1_score(targets[:, button].astype(bool), preds[:, button], zero_division=0)
        for button in range(targets.shape[1])
    ]
    acc = [
        accuracy_score(targets[:, button].astype(bool), preds[:, button])
        for button in range(targets.shape[1])
    ]
    return f1, acc


def get_f1_acc_per_run_prl(data_path, run_list, model, batch_size, device, n_jobs):
    f1_acc_scores = Parallel(n_jobs=n_jobs)(
        delayed(f1_acc)(data_path, run, model, batch_size, device)
        for run in tqdm(run_list, desc="Compute f1 and accuracy")
    )
    f1_scores = np.array([f1 for f1, _ in f1_acc_scores])
    acc_scores = np.array([acc for _, acc in f1_acc_scores])
    return f1_scores, acc_scores


def evaluate(cfg, ckpt_path, inputs_paths, split_paths, integration_path, out_dir,
             device="cuda", levels=None):
    """Evaluate one PPO checkpoint: similarity to each subject's presses, then free play.

    `inputs_paths` and `split_paths` map each subject to its inputs file and split.
    `levels` restricts free play (run-smoke); default: all 22 levels.
    """
    rng = np.random.default_rng(seed=cfg.seed)
    device = device if torch.cuda.is_available() else "cpu"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = PPO(n_in=4, n_actions=12)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    torch.set_grad_enabled(False)
    model.eval()
    model = model.to(device)

    # Similarity to subjects' actions
    val_sim_df = {"subject": [], "run": [], "button": [], "accuracy": [], "f1": []}
    test_sim_df = {"subject": [], "run": [], "button": [], "accuracy": [], "f1": []}
    ood_sim_df = {"subject": [], "run": [], "button": [], "accuracy": [], "f1": []}
    for subject in SUBJECTS_LIST:
        if subject not in inputs_paths:
            continue
        sub_preproc_path = str(inputs_paths[subject])
        sub_split_path = split_paths[subject]
        data_file = h5py.File(sub_preproc_path, "r")
        splits = json.load(open(sub_split_path, "r"))
        val_run_list = splits["validation"]
        test_run_list = splits["test"]
        ood_run_list = [
            run
            for run in data_file.keys()
            if CATEGORIES["remaining"][0] in run or CATEGORIES["remaining"][1] in run
        ]
        val_f1_score, val_acc_score = get_f1_acc_per_run_prl(
            sub_preproc_path, val_run_list, model, cfg.batch_size, device, cfg.n_jobs
        )
        for i, run in enumerate(val_run_list):
            for j in range(6):
                val_sim_df["subject"].append(subject)
                val_sim_df["run"].append(run)
                val_sim_df["button"].append(BUTTON_NAMES[j])
                val_sim_df["accuracy"].append(val_acc_score[i, j])
                val_sim_df["f1"].append(val_f1_score[i, j])
        test_f1_score, test_acc_score = get_f1_acc_per_run_prl(
            sub_preproc_path, test_run_list, model, cfg.batch_size, device, cfg.n_jobs
        )
        for i, run in enumerate(test_run_list):
            for j in range(6):
                test_sim_df["subject"].append(subject)
                test_sim_df["run"].append(run)
                test_sim_df["button"].append(BUTTON_NAMES[j])
                test_sim_df["accuracy"].append(test_acc_score[i, j])
                test_sim_df["f1"].append(test_f1_score[i, j])
        ood_f1_score, ood_acc_score = get_f1_acc_per_run_prl(
            sub_preproc_path, ood_run_list, model, cfg.batch_size, device, cfg.n_jobs
        )
        for i, run in enumerate(ood_run_list):
            for j in range(6):
                ood_sim_df["subject"].append(subject)
                ood_sim_df["run"].append(run)
                ood_sim_df["button"].append(BUTTON_NAMES[j])
                ood_sim_df["accuracy"].append(ood_acc_score[i, j])
                ood_sim_df["f1"].append(ood_f1_score[i, j])
    pd.DataFrame(val_sim_df).to_csv(out_dir / "validation_sub_similarity.csv")
    pd.DataFrame(test_sim_df).to_csv(out_dir / "test_sub_similarity.csv")
    pd.DataFrame(ood_sim_df).to_csv(out_dir / "ood_sub_similarity.csv")

    # Performance playing the game
    play_levels = [lvl for lvl in CATEGORIES["all"] if levels is None or lvl in levels]
    for i_level, level in enumerate(play_levels):
        level = f"Level{level[1]}-{level[3]}"
        print(f"{level}, {i_level + 1}/{len(play_levels)}")
        # init emulators
        retro.data.Integrations.add_custom_path(str(Path(integration_path).resolve()))
        emulators = []
        for _ in range(cfg.n_runs):
            emulators.append(make_emulator(level))

        # get first frames
        run_frames = [[] for _ in range(cfg.n_runs)]
        run_actions = [[] for _ in range(cfg.n_runs)]
        max_x_per_life = [[{"max_x": 0, "died": False}] for _ in range(cfg.n_runs)]
        max_x_per_game = [[{"max_x": 0, "game_over": False}] for _ in range(cfg.n_runs)]
        life_count = [2] * cfg.n_runs
        actions = [0] * 6
        for i in range(cfg.n_runs):
            emulators[i].reset()
            # Get enough frames for context + skip unactionable frames
            for j in range(110):
                obs, _rew, _term, _trunc, _info = emulators[i].step(
                    add_unused_buttons(actions)
                )
                run_frames[i].append(obs)
                run_actions[i].append(actions)

        pbar = tqdm(desc="frames", total=cfg.max_frames)
        n_frames = 0
        done = [False] * cfg.n_runs
        while n_frames < cfg.max_frames:
            if not n_frames % cfg.pred_rate:
                # Predict new actions
                context_frames = [
                    preprocess_frames(ff[-16:], 4, 4) for ff in run_frames
                ]
                context_frames = np.stack(context_frames)
                frames_input = torch.tensor(
                    context_frames, dtype=torch.float32, device=device
                )
                logits = model(frames_input)[0].detach().cpu().numpy()
                probs = softmax(logits, axis=1)
                actions = [rng.choice(np.arange(12), p=p) for p in probs]
                actions = [complex_movement_to_button_presses(a) for a in actions]
                pbar.update(cfg.pred_rate)

            for i in range(cfg.n_runs):
                # Emulators step
                act = actions[i].tolist()
                obs, _rew, _term, _trunc, info = emulators[i].step(
                    add_unused_buttons(act)
                )
                done[i] = _term or _trunc
                if done[i]:
                    emulators[i].reset()
                run_frames[i].append(obs)
                run_actions[i].append(act)
                # Update max x values. QUIRK (kept, decision 0006): 255 * hi + lo,
                # where the training environment uses 256 * hi + lo.
                max_x_per_life[i][-1]["max_x"] = max(
                    255 * int(info["xscrollHi"]) + int(info["xscrollLo"]),
                    max_x_per_life[i][-1]["max_x"],
                )
                max_x_per_game[i][-1]["max_x"] = max(
                    255 * int(info["xscrollHi"]) + int(info["xscrollLo"]),
                    max_x_per_game[i][-1]["max_x"],
                )
                if int(info["lives"]) < life_count[i]:
                    max_x_per_life[i][-1]["died"] = True
                    max_x_per_life[i].append({"max_x": 0, "died": False})
                    if int(info["lives"]) == -1:
                        max_x_per_game[i][-1]["game_over"] = True
                        max_x_per_game[i].append({"max_x": 0, "game_over": False})
                life_count[i] = int(info["lives"])

            n_frames += 1

        pbar.close()
        for emulator in emulators:
            emulator.close()

        np.save(out_dir / f"actions_{level}.npy", np.array(actions))
        save_score(out_dir, max_x_per_life, max_x_per_game, level)
        Parallel(n_jobs=cfg.n_jobs)(
            delayed(save_video)(out_dir / f"{level}_{i}.mp4", run_frames[i])
            for i in range(len(run_frames))
        )

