import cv2
import numpy as np
import torch
from tqdm import tqdm

from analysis.inputs import load_samples
from analysis.models import PPO

BUTTON_NAMES = ["run", "up", "down", "left", "right", "jump"]


def save_video(path, frames):
    """Save RGB frames to a 60 fps video file.

    ppo_study used scikit-video, unmaintained and broken on numpy 2; the videos
    are a by-product of the evaluation (no score is read from them).
    """
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (width, height))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def get_predictions_and_targets(data_file, run_list, model, batch_size, device):
    """Return the predictions and targets for the given runs and model.

    Args:
        data_file: h5py object, the inputs file of a subject (`analysis.inputs`).
        run_list: list of strings with the run names.
        model: torch model to use to predict the actions.
        batch_size: int, batch size to use.
        device: string, torch device to use.

    Returns:
        tuple, predictions and targets as numpy arrays.
    """
    predictions = []
    target_actions = []
    if len(run_list) > 1:
        run_list = tqdm(run_list, desc="Get model predictions")
    for run in run_list:
        frames, actions = load_samples(data_file[run])
        target_actions.append(actions)
        for i in range(0, len(frames), batch_size):
            batch_frames = frames[i : i + batch_size]
            with torch.no_grad():
                preds = model(
                    torch.from_numpy(batch_frames.astype(np.float32)).to(device)
                )
            if isinstance(model, PPO):
                preds = preds[0]
            preds = preds.detach().cpu().numpy()
            predictions.append(preds)

    predictions = np.concatenate(predictions)
    target_actions = np.concatenate(target_actions)
    assert predictions.shape[0] == target_actions.shape[0]
    return predictions, target_actions
