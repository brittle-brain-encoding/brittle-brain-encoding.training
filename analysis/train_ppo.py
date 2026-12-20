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
"""

import csv
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from analysis.models import PPO
from analysis.ppo.env import MultipleEnvironments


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
    loss_log_file = open(out_dir / "loss_log.csv", "w", newline="")
    loss_log_writer = csv.DictWriter(
        loss_log_file,
        fieldnames=[
            "episode",
            "epoch",
            "batch",
            "actor_loss",
            "critic_loss",
            "entropy_loss",
            "total_loss",
        ],
    )
    loss_log_writer.writeheader()
    player_actions_h5 = h5py.File(spawns_path, "r")
    player_actions_dict = {
        lvl: player_actions_h5[lvl][:]
        for lvl in player_actions_h5.keys()
        if levels is None or lvl in levels
    }
    if len(player_actions_dict) != cfg.num_processes:
        raise ValueError(f"num_processes={cfg.num_processes} but "
                         f"{len(player_actions_dict)} levels: one process per level.")
    envs = MultipleEnvironments(player_actions_dict, Path(int_path).resolve())
    model = PPO(**cfg.model.params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    [agent_conn.send(("reset", None)) for agent_conn in envs.agent_conns]
    curr_states = [agent_conn.recv() for agent_conn in envs.agent_conns]
    curr_states = torch.from_numpy(np.stack(curr_states, 0)).to(device)
    for curr_episode in range(cfg.max_episode):
        # Checkpointing
        if curr_episode % cfg.save_interval == 0 and curr_episode > 0:
            torch.save(
                model.state_dict(),
                out_dir / f"checkpoints/ppo_mario_ep-{curr_episode}.pt",
            )
            torch.save(model.state_dict(), out_dir / "ppo_mario.pt")
        old_log_policies = []
        actions = []
        values = []
        states = []
        rewards = []
        dones = []
        # Collect rollouts
        for _ in range(cfg.num_local_steps):
            states.append(curr_states)
            logits, value = model(curr_states)
            values.append(value.squeeze())
            policy = F.softmax(logits, dim=1)
            old_m = Categorical(policy)
            action = old_m.sample()
            actions.append(action)
            old_log_policy = old_m.log_prob(action)
            old_log_policies.append(old_log_policy)
            [
                agent_conn.send(("step", act))
                for agent_conn, act in zip(envs.agent_conns, action.cpu())
            ]

            state, reward, done, info = zip(
                *[agent_conn.recv() for agent_conn in envs.agent_conns]
            )
            state = torch.from_numpy(np.stack(state, 0)).to(device)
            reward = torch.tensor(reward, device=device, dtype=torch.float)
            done = torch.tensor(done, device=device, dtype=torch.float)
            rewards.append(reward)
            dones.append(done)
            curr_states = state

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
        print("Episode: {}. Total loss: {}".format(curr_episode, total_loss))

    # Final weights, after the last episode (not saved by ppo_study)
    torch.save(
        model.state_dict(),
        out_dir / f"checkpoints/ppo_mario_ep-{cfg.max_episode}.pt",
    )
    torch.save(model.state_dict(), out_dir / "ppo_mario.pt")
    envs.close()
    loss_log_file.close()

