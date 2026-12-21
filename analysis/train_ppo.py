"""Train the PPO agent: ppo_study's scripts/train_ppo.py at bf6acb9.

The training loop is unchanged. Hydra is replaced by explicit arguments: the
config comes from conf/ppo.yaml (`analysis.config.load`), and the paths are given
by the `run-train-ppo` task. `levels` restricts the environments (run-smoke).
Checkpoints are written every `save_interval` episodes, from `save_interval` on,
to `out_dir/checkpoints/ppo_mario_ep-<N>.pt`, with the latest also copied to
`out_dir/ppo_mario.pt`; losses go to `out_dir/loss_log.csv`. `ep-<N>` holds the
weights after N episodes of updates. ppo_study saved only at the start of an
episode, so the last `max_episode % save_interval` episodes (or `save_interval`,
when it divides `max_episode`) were never saved: the final weights are now also
written, as `ppo_mario_ep-<max_episode>.pt`. The training itself is unchanged.

Each episode is timed (wall clock, `time.perf_counter`, no effect on the random
stream) into `out_dir/timing_log.csv`: `rollout_s` (collecting the rollout),
`policy_s` and `env_wait_s` (its two parts: the model's forward pass and sampling,
synchronized by `action.cpu()`, and the wait for the emulators' replies) and
`update_s` (GAE and the PPO epochs).

After each episode's update, each emulator worker is asked for its counters (the
"stats" request, outside the clocks above; no effect on the random streams or the
outputs). `out_dir/env_log.csv` has one row per environment and episode: `steps`
(agent steps), `step_frames` (emulator frames run by those steps, 4 per step unless a
game ended), `resets`, `reset_frames` (spawn presses the emulator ran in the
resets: since issue #2, only those after the restored snapshot, `CustomWrapper` in
analysis/ppo/env.py), `busy_s` (the worker's own time serving the trainer's
requests) and `reset_s` (its part spent in resets). `timing_log.csv` adds their sums
over environments: `steps`, `emulator_frames` (step and reset frames), `resets`,
`reset_frames`, and `env_busy_mean_s` (mean of `busy_s`) and `env_reset_sum_s` (sum
of `reset_s`). The first resets, before episode 0, are not counted. If `env_wait_s`
is much larger than `env_busy_mean_s`, the workers spend the wait on each other; if
`env_reset_sum_s` is close to `env_wait_s`, resets take it.

Exact resume (added): with each weights checkpoint, and after the final weights, the
run's whole state is written to `out_dir/ppo_resume.pt` (one file, overwritten;
contents in analysis/ppo/resume.py). Writing it draws from no random stream. When
that file is there, `train` continues from it instead of starting fresh: same
model, optimizer, emulators, reward bookkeeping and random states, each log cut back
to its saved length and appended to, so a stopped run that is resumed is the same
training as one that never stopped. Every config key but `max_episode` must match
the saved one: a finished run can be extended, not changed. A run stopped before
its first save starts over.
"""

import csv
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from analysis.models import PPO
from analysis.ppo.env import MultipleEnvironments
from analysis.ppo.resume import RESUME_NAME, cut_log, load_resume, restore, save_resume

ENV_LOG_FIELDS = ["steps", "step_frames", "resets", "reset_frames", "busy_s", "reset_s"]
LOG_FIELDS = {
    "loss_log.csv": ["episode", "epoch", "batch", "actor_loss", "critic_loss",
                     "entropy_loss", "total_loss"],
    "timing_log.csv": ["episode", "rollout_s", "policy_s", "env_wait_s", "update_s",
                       "steps", "emulator_frames", "resets", "reset_frames",
                       "env_busy_mean_s", "env_reset_sum_s"],
    "env_log.csv": ["episode", "level", *ENV_LOG_FIELDS],
}


def train(cfg, spawns_path, int_path, out_dir, levels=None):
    """Train the PPO agent with config `cfg`."""
    device = "cpu"
    if "cuda" in cfg.device and torch.cuda.is_available():
        device = cfg.device
    if device != "cpu":
        torch.cuda.manual_seed(cfg.seed)
    else:
        torch.manual_seed(cfg.seed)
    out_dir = Path(out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    player_actions_h5 = h5py.File(spawns_path, "r")
    player_actions_dict = {
        lvl: player_actions_h5[lvl][:]
        for lvl in player_actions_h5.keys()
        if levels is None or lvl in levels
    }
    if len(player_actions_dict) != cfg.num_processes:
        raise ValueError(f"num_processes={cfg.num_processes} but "
                         f"{len(player_actions_dict)} levels: one process per level.")
    resume_path = out_dir / RESUME_NAME
    resume = None
    if resume_path.is_file():  # checked before any log is touched
        resume = load_resume(resume_path, cfg, list(player_actions_dict), device)
    logs = _open_logs(out_dir, resume and resume["log_offsets"])
    log_files = {name: log_file for name, (log_file, _) in logs.items()}
    loss_log_writer = logs["loss_log.csv"][1]
    timing_log_file, timing_log_writer = logs["timing_log.csv"]
    env_log_file, env_log_writer = logs["env_log.csv"]
    envs = MultipleEnvironments(player_actions_dict, Path(int_path).resolve())
    model = PPO(**cfg.model.params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if resume is None:
        [agent_conn.send(("reset", None)) for agent_conn in envs.agent_conns]
        curr_states = [agent_conn.recv() for agent_conn in envs.agent_conns]
        curr_states = torch.from_numpy(np.stack(curr_states, 0)).to(device)
        first_episode = 0
    else:
        curr_states = restore(resume, model, optimizer, envs, device)
        first_episode = resume["episode"]
        print(f"Resuming at episode {first_episode}")
    env_stats(envs)  # drop the first resets: episode 0 counts only its own
    for curr_episode in range(first_episode, cfg.max_episode):
        # Checkpointing
        if curr_episode % cfg.save_interval == 0 and curr_episode > 0:
            torch.save(
                model.state_dict(),
                out_dir / f"checkpoints/ppo_mario_ep-{curr_episode}.pt",
            )
            torch.save(model.state_dict(), out_dir / "ppo_mario.pt")
            save_resume(resume_path, curr_episode, model, optimizer, curr_states, envs,
                        player_actions_dict, cfg, log_files, device)
        old_log_policies = []
        actions = []
        values = []
        states = []
        rewards = []
        dones = []
        policy_s = 0.0
        env_wait_s = 0.0
        rollout_start = time.perf_counter()
        # Collect rollouts
        for _ in range(cfg.num_local_steps):
            step_start = time.perf_counter()
            states.append(curr_states)
            logits, value = model(curr_states)
            values.append(value.squeeze())
            policy = F.softmax(logits, dim=1)
            old_m = Categorical(policy)
            action = old_m.sample()
            actions.append(action)
            old_log_policy = old_m.log_prob(action)
            old_log_policies.append(old_log_policy)
            action_cpu = action.cpu()
            sent_at = time.perf_counter()
            policy_s += sent_at - step_start
            # Changed (issue #2): each action goes as a Python int, not as a 0-dim
            # tensor, which torch.multiprocessing moves to shared memory at every send.
            # Same values.
            [
                agent_conn.send(("step", act))
                for agent_conn, act in zip(envs.agent_conns, action_cpu.tolist())
            ]

            state, reward, done, info = zip(
                *[agent_conn.recv() for agent_conn in envs.agent_conns]
            )
            env_wait_s += time.perf_counter() - sent_at
            state = torch.from_numpy(np.stack(state, 0)).to(device)
            reward = torch.tensor(reward, device=device, dtype=torch.float)
            done = torch.tensor(done, device=device, dtype=torch.float)
            rewards.append(reward)
            dones.append(done)
            curr_states = state

        update_start = time.perf_counter()
        _, next_value = model(curr_states)
        next_value = next_value.squeeze()
        old_log_policies = torch.cat(old_log_policies).detach()
        actions = torch.cat(actions)
        values = torch.cat(values).detach()
        states = torch.cat(states)
        # Compute the Generalized Advantage Estimate
        gae = 0
        R = []
        for value, reward, done in list(zip(values, rewards, dones))[::-1]:
            gae = gae * cfg.gamma * cfg.tau
            gae = (
                gae
                + reward
                + cfg.gamma * next_value.detach() * (1 - done)
                - value.detach()
            )
            next_value = value
            R.append(gae + value)
        R = R[::-1]
        R = torch.cat(R).detach()
        advantages = R - values
        # Update the model
        for i in range(cfg.num_epochs):
            indice = torch.randperm(cfg.num_local_steps * cfg.num_processes)
            for j in range(cfg.n_batch):
                batch_indices = indice[
                    int(
                        j * (cfg.num_local_steps * cfg.num_processes / cfg.n_batch)
                    ) : int(
                        (j + 1)
                        * (cfg.num_local_steps * cfg.num_processes / cfg.n_batch)
                    )
                ]
                logits, value = model(states[batch_indices])
                new_policy = F.softmax(logits, dim=1)
                new_m = Categorical(new_policy)
                new_log_policy = new_m.log_prob(actions[batch_indices])
                ratio = torch.exp(new_log_policy - old_log_policies[batch_indices])
                actor_loss = -torch.mean(
                    torch.min(
                        ratio * advantages[batch_indices],
                        torch.clamp(ratio, 1.0 - cfg.epsilon, 1.0 + cfg.epsilon)
                        * advantages[batch_indices],
                    )
                )
                critic_loss = F.smooth_l1_loss(R[batch_indices], value.squeeze())
                entropy_loss = torch.mean(new_m.entropy())
                total_loss = actor_loss + critic_loss - cfg.beta * entropy_loss
                optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                loss_log_writer.writerow(
                    {
                        "episode": curr_episode,
                        "epoch": i,
                        "batch": j,
                        "actor_loss": actor_loss.item(),
                        "critic_loss": critic_loss.item(),
                        "entropy_loss": entropy_loss.item(),
                        "total_loss": total_loss.item(),
                    }
                )
        update_end = time.perf_counter()
        stats = env_stats(envs)
        for level, row in zip(player_actions_dict, stats):
            env_log_writer.writerow({"episode": curr_episode, "level": level,
                                     **{k: row[k] for k in ENV_LOG_FIELDS}})
        env_log_file.flush()
        timing_log_writer.writerow(
            {
                "episode": curr_episode,
                "rollout_s": update_start - rollout_start,
                "policy_s": policy_s,
                "env_wait_s": env_wait_s,
                "update_s": update_end - update_start,
                "steps": sum(r["steps"] for r in stats),
                "emulator_frames": sum(r["step_frames"] + r["reset_frames"] for r in stats),
                "resets": sum(r["resets"] for r in stats),
                "reset_frames": sum(r["reset_frames"] for r in stats),
                "env_busy_mean_s": sum(r["busy_s"] for r in stats) / len(stats),
                "env_reset_sum_s": sum(r["reset_s"] for r in stats),
            }
        )
        timing_log_file.flush()
        print("Episode: {}. Total loss: {}".format(curr_episode, total_loss))

    # Final weights, after the last episode (not saved by ppo_study)
    torch.save(
        model.state_dict(),
        out_dir / f"checkpoints/ppo_mario_ep-{cfg.max_episode}.pt",
    )
    torch.save(model.state_dict(), out_dir / "ppo_mario.pt")
    save_resume(resume_path, cfg.max_episode, model, optimizer, curr_states, envs,
                player_actions_dict, cfg, log_files, device)
    envs.close()
    for log_file in log_files.values():
        log_file.close()


def _open_logs(out_dir, offsets=None):
    """One (file, writer) per log of LOG_FIELDS. Fresh: written from the header on.
    Resumed (`offsets`, from the state): cut back to the saved length, appended to."""
    logs = {}
    for name, fields in LOG_FIELDS.items():
        path = out_dir / name
        if offsets is None:
            log_file = open(path, "w", newline="")
        else:
            cut_log(path, offsets[name])
            log_file = open(path, "a", newline="")
        writer = csv.DictWriter(log_file, fieldnames=fields)
        if offsets is None:
            writer.writeheader()
        logs[name] = (log_file, writer)
    return logs


def env_stats(envs):
    """Each worker's counters since the last call (`CustomWrapper.pop_stats`, plus
    `busy_s`), in the order of the environments."""
    [agent_conn.send(("stats", None)) for agent_conn in envs.agent_conns]
    return [agent_conn.recv() for agent_conn in envs.agent_conns]

