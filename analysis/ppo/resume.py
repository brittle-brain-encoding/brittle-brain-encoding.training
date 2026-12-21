"""The PPO resume state (added, not in ppo_study): one file, `out_dir/ppo_resume.pt`.

It holds what an uninterrupted run carries from one episode to the next, so a run
continued from it is the same training: `episode` (the next one to run), the model
and optimizer state dicts, the torch random states (`torch_rng`, and `cuda_rng` on
a GPU: actions are sampled on the device, `torch.randperm` draws on the CPU), the
current observations, each environment's `CustomWrapper.get_state` (emulator,
frame stack, reward bookkeeping, spawn stream) with `levels` in their order, the
byte length of each log, the config and the device. Saving reads these and draws
from no random stream. The file is written to a `.tmp` first, then moved onto the
old one, so a job killed while writing leaves the previous state whole.
"""

import os
from pathlib import Path

import torch
from omegaconf import OmegaConf

RESUME_NAME = "ppo_resume.pt"


def save_resume(path, episode, model, optimizer, curr_states, envs, levels, cfg,
                log_files, device):
    """Write the state before `episode`; `log_files` maps each log's name to its file."""
    for log_file in log_files.values():
        log_file.flush()
    [agent_conn.send(("get_state", None)) for agent_conn in envs.agent_conns]
    env_states = [agent_conn.recv() for agent_conn in envs.agent_conns]
    state = {
        "episode": episode,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "curr_states": curr_states.cpu(),
        "envs": env_states,
        "levels": list(levels),
        "log_offsets": {name: os.path.getsize(f.name) for name, f in log_files.items()},
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "device": str(device),
    }
    if str(device) != "cpu":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _read(path):
    # weights_only=False: the file holds numpy arrays and emulator bytes, and it is
    # one this code wrote, in the run's own folder.
    return torch.load(path, map_location="cpu", weights_only=False)


def resume_episode(out_dir):
    """The next episode of the resume state in `out_dir`, or None when there is none."""
    path = Path(out_dir) / RESUME_NAME
    return _read(path)["episode"] if path.is_file() else None


def _flat(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            flat.update(_flat(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def load_resume(path, cfg, levels, device):
    """The state in `path`, refused unless it continues this very run.

    A run may be extended (a larger `max_episode`), not changed: the levels, the
    device and every other config key must be those it was saved with.
    """
    state = _read(path)
    hint = "remove it to start over, or run with the config it was saved with"
    if state["levels"] != list(levels):
        raise ValueError(f"{path} was saved for levels {state['levels']}, not "
                         f"{list(levels)}: {hint}.")
    if state["device"] != str(device):
        raise ValueError(f"{path} was saved on device {state['device']}, not "
                         f"{device}: {hint}.")
    saved, now = _flat(state["cfg"]), _flat(OmegaConf.to_container(cfg, resolve=True))
    for key in sorted(set(saved) | set(now)):
        if key != "max_episode" and saved.get(key) != now.get(key):
            raise ValueError(f"{path} was saved with {key}={saved.get(key)!r}, not "
                             f"{now.get(key)!r}: {hint}.")
    if state["episode"] > cfg.max_episode:
        raise ValueError(f"{path} is at episode {state['episode']}, past "
                         f"max_episode={cfg.max_episode}.")
    return state


def restore(state, model, optimizer, envs, device):
    """Put the state back into a freshly built run; returns the current observations.

    The random states go last: building the model has drawn from them.
    """
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    for agent_conn, env_state in zip(envs.agent_conns, state["envs"]):
        agent_conn.send(("set_state", env_state))
    [agent_conn.recv() for agent_conn in envs.agent_conns]
    torch.set_rng_state(state["torch_rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return state["curr_states"].to(device)


def cut_log(path, offset):
    """Cut a log back to the length it had when the state was saved."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size < offset:
        raise ValueError(f"{path} is missing or shorter than the resume state says "
                         f"({offset} bytes): the run folder is not the one it was saved in.")
    with open(path, "r+b") as f:
        f.truncate(offset)
