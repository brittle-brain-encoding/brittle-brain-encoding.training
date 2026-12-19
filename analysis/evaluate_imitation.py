"""Behaviour evaluation of the Imitation model: ppo_study's scripts/evaluate_imitation.py at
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
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

from analysis.datasets.splitting import CATEGORIES
from analysis.models import ImitationModel
from analysis.ppo.emulation import add_unused_buttons, make_emulator, save_score
from analysis.ppo.env import preprocess_frames
from analysis.ppo.evaluation import BUTTON_NAMES, get_predictions_and_targets, save_video


def f1_acc(data_path, run, model, batch_size, device, threshold):
    data_file = h5py.File(data_path, "r")
    preds, targets = get_predictions_and_targets(
        data_file, [run], model, batch_size, device
    )
    preds = preds > threshold
    f1 = [
        f1_score(targets[:, button], preds[:, button], zero_division=0)
        for button in range(targets.shape[1])
    ]
    acc = [
        accuracy_score(targets[:, button], preds[:, button])
        for button in range(targets.shape[1])
    ]
    return f1, acc


def get_f1_acc_per_run_prl(
    data_path, run_list, model, batch_size, device, threshold, n_jobs
):
    f1_acc_scores = Parallel(n_jobs=n_jobs)(
        delayed(f1_acc)(data_path, run, model, batch_size, device, threshold)
        for run in tqdm(run_list, desc="Compute f1 and accuracy")
    )
    f1_scores = np.array([f1 for f1, _ in f1_acc_scores])
    acc_scores = np.array([acc for _, acc in f1_acc_scores])
    return f1_scores, acc_scores


def evaluate(cfg, ckpt_path, inputs_path, split_path, integration_path, out_dir,
             device="cuda", levels=None):
    """Evaluate one Imitation checkpoint on its subject: F1 and accuracy per button
    (thresholds tuned on training), then free play. `levels` restricts free play.
    """
    device = device if torch.cuda.is_available() else "cpu"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = ImitationModel.load_from_checkpoint(ckpt_path, map_location=device)
    torch.set_grad_enabled(False)
    model.eval()
    model = model.to(device)

    # Get model predictions and targets
    tng_preds = []
    tng_targets = []
    val_preds = []
    val_targets = []
    test_preds = []
    test_targets = []
    preproc_path = str(inputs_path)
    data_file = h5py.File(preproc_path, "r")
    split = json.load(open(split_path, "r"))
    tng_run_list = split["training"]
    val_run_list = split["validation"]
    test_run_list = split["test"]
    ood_run_list = [
        run
        for run in data_file.keys()
        if CATEGORIES["remaining"][0] in run or CATEGORIES["remaining"][1] in run
    ]

    tng_preds, tng_targets = get_predictions_and_targets(
        data_file, tng_run_list, model, cfg.batch_size, device
    )
    val_preds, val_targets = get_predictions_and_targets(
        data_file, val_run_list, model, cfg.batch_size, device
    )
    test_preds, test_targets = get_predictions_and_targets(
        data_file, test_run_list, model, cfg.batch_size, device
    )
    ood_preds, ood_targets = get_predictions_and_targets(
        data_file, ood_run_list, model, cfg.batch_size, device
    )

    # Find best threshold
    acc_results = []
    f1_results = []
    val_sim_df = {"run": [], "button": [], "accuracy": [], "f1": []}
    test_sim_df = {"run": [], "button": [], "accuracy": [], "f1": []}
    ood_sim_df = {"run": [], "button": [], "accuracy": [], "f1": []}
    for button in tqdm(range(tng_targets.shape[1]), desc="Finding best thresholds"):
        best_f1 = {"thres": 0.5, "f1": 0, "acc": None}
        best_acc = {"thres": 0.5, "f1": None, "acc": 0}
        for thres in np.arange(0.01, 1, 0.01):
            y_pred = tng_preds[:, button] > thres
            y_true = tng_targets[:, button].astype(bool)
            f1 = f1_score(y_true, y_pred)
            acc = accuracy_score(y_true, y_pred)
            if f1 > best_f1["f1"]:
                best_f1["thres"] = thres
                best_f1["f1"] = f1
                best_f1["acc"] = acc
            if acc > best_acc["acc"]:
                best_acc["thres"] = thres
                best_acc["f1"] = f1
                best_acc["acc"] = acc
        acc_results.append(best_acc)
        f1_results.append(best_f1)
    with open(out_dir / "best_thresholds.json", "w") as f:
        json.dump({"best_acc": acc_results, "best_f1": f1_results}, f, indent=2)
    best_thres_f1 = np.array([d["thres"] for d in f1_results])
    np.save(
        out_dir / "best_thresholds_f1_score.npy",
        best_thres_f1,
    )

    val_f1_score, val_acc_score = get_f1_acc_per_run_prl(
        preproc_path,
        val_run_list,
        model,
        cfg.batch_size,
        device,
        best_thres_f1,
        cfg.n_jobs,
    )
    for i, run in enumerate(val_run_list):
        for j in range(6):
            val_sim_df["run"].append(run)
            val_sim_df["button"].append(BUTTON_NAMES[j])
            val_sim_df["accuracy"].append(val_acc_score[i, j])
            val_sim_df["f1"].append(val_f1_score[i, j])
    test_f1_score, test_acc_score = get_f1_acc_per_run_prl(
        preproc_path,
        test_run_list,
        model,
        cfg.batch_size,
        device,
        best_thres_f1,
        cfg.n_jobs,
    )
    for i, run in enumerate(test_run_list):
        for j in range(6):
            test_sim_df["run"].append(run)
            test_sim_df["button"].append(BUTTON_NAMES[j])
            test_sim_df["accuracy"].append(test_acc_score[i, j])
            test_sim_df["f1"].append(test_f1_score[i, j])
    ood_f1_score, ood_acc_score = get_f1_acc_per_run_prl(
        preproc_path,
        ood_run_list,
        model,
        cfg.batch_size,
        device,
        best_thres_f1,
        cfg.n_jobs,
    )
    # QUIRK (kept, decision 0006): OOD scores go to the test table, so
    # ood_sub_similarity.csv is empty.
    for i, run in enumerate(ood_run_list):
        for j in range(6):
            test_sim_df["run"].append(run)
            test_sim_df["button"].append(BUTTON_NAMES[j])
            test_sim_df["accuracy"].append(ood_acc_score[i, j])
            test_sim_df["f1"].append(ood_f1_score[i, j])

    pd.DataFrame(val_sim_df).to_csv(out_dir / "validation_sub_similarity.csv")
    pd.DataFrame(test_sim_df).to_csv(out_dir / "test_sub_similarity.csv")
    pd.DataFrame(ood_sim_df).to_csv(out_dir / "ood_sub_similarity.csv")

    # Generate runs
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
        actions = [0, 0, 0, 0, 1, 0]  # go right
        for i in range(cfg.n_runs):
            emulators[i].reset()
            # Get enough frames for context + skip unactionable frames
            for j in range(120):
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
                preds = model(frames_input).detach().cpu().numpy()
                actions = preds > best_thres_f1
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

