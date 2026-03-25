#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

import thinker.util as util
from thinker.actor_net import ActorNet
from thinker.main import Env
from thinker.util import create_env_out, init_env_out


def _to_numpy(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _stack_list(values):
    if not values:
        return None
    return np.stack(values, axis=0)


def _action_to_list(action_tensor):
    arr = _to_numpy(action_tensor)
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return [int(arr.item())]
    return arr.astype(np.int64).reshape(-1).tolist()


def resolve_ckpdir(savedir: str, xpid: str) -> Path:
    ckpdir = Path(savedir).expanduser()
    if xpid:
        ckpdir = ckpdir / xpid
    if ckpdir.is_symlink():
        ckpdir = Path(os.readlink(ckpdir))
    return ckpdir.resolve()


def main():
    parser = argparse.ArgumentParser(description="Evaluate Thinker checkpoint and log episodes.")
    parser.add_argument("--savedir", default="./logs", help="Base run directory (or run dir if --xpid is empty).")
    parser.add_argument("--xpid", default="latest", help="Run id (folder name under --savedir).")
    parser.add_argument("--episodes", type=int, default=50, help="Number of episodes to evaluate.")
    parser.add_argument("--seed", type=int, default=0, help="Environment base seed.")
    parser.add_argument("--outdir", default="./eval_logs", help="Output directory for evaluation logs.")
    parser.add_argument("--max_steps_per_episode", type=int, default=5000, help="Hard cap on real steps per episode.")
    parser.add_argument("--include_tree_reps", action="store_true", help="Also log tree_reps each timestep.")
    args = parser.parse_args()

    ckpdir = resolve_ckpdir(args.savedir, args.xpid)
    config_path = ckpdir / "config_c.yaml"
    actor_ckp_path = ckpdir / "ckp_actor.tar"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config: {config_path}")
    if not actor_ckp_path.is_file():
        raise FileNotFoundError(f"Missing actor checkpoint: {actor_ckp_path}")

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    flags = util.create_flags(str(config_path), save_flags=False)
    if "Sokoban" not in flags.name:
        raise ValueError(
            f"Checkpoint config is not Sokoban (flags.name={flags.name!r}). "
            "Use a Sokoban-trained Thinker run."
        )
    env = Env(
        name=flags.name,
        env_n=1,
        base_seed=args.seed,
        gpu=False,
        train_model=False,
        parallel=False,
        savedir=str(ckpdir.parent),
        xpid=ckpdir.name,
        ckp=True,
        return_x=True,
    )

    actor_param = {
        "obs_space": env.observation_space,
        "action_space": env.action_space,
        "flags": flags,
        "tree_rep_meaning": env.get_tree_rep_meaning(),
    }
    actor_net = ActorNet(**actor_param)
    checkpoint = torch.load(str(actor_ckp_path), torch.device("cpu"))
    actor_net.set_weights(checkpoint["actor_net_state_dict"])
    actor_net.eval()

    returns = []
    solved_flags = []
    episodes_written = 0

    state, info = env.reset()
    env_out = init_env_out(state, info, flags, actor_net.dim_actions, actor_net.tuple_action)
    actor_state = actor_net.initial_state(batch_size=1)

    episode_obs = []
    episode_actions = []
    episode_rewards = []
    episode_hs = []
    episode_tree_reps = []
    real_steps_in_ep = 0

    while episodes_written < args.episodes:
        with torch.no_grad():
            actor_out, actor_state = actor_net(env_out, actor_state)

        action_pri, action_reset = actor_out.action

        episode_obs.append(_to_numpy(env_out.real_states[0, 0]))
        episode_actions.append(_action_to_list(action_pri[0, 0]))
        episode_hs.append(_to_numpy(env_out.hs[0, 0]))
        if args.include_tree_reps:
            episode_tree_reps.append(_to_numpy(env_out.tree_reps[0, 0]))

        state, reward, done, truncated_done, info = env.step(action_pri, action_reset)
        env_out = create_env_out(action_pri, state, reward, done, truncated_done, info, flags)
        episode_rewards.append(float(_to_numpy(env_out.reward[0, 0]).reshape(-1)[0]))

        real_step = bool(((info["step_status"] == 0) | (info["step_status"] == 3))[0])
        if real_step:
            real_steps_in_ep += 1

        ep_done = bool(torch.any(env_out.real_done).item()) or real_steps_in_ep >= args.max_steps_per_episode
        if not ep_done:
            continue

        ep_return = float(_to_numpy(env_out.episode_return[env_out.real_done][:, 0]).reshape(-1)[0]) if bool(torch.any(env_out.real_done).item()) else float(np.sum(episode_rewards))
        returns.append(ep_return)
        solved = ep_return > 0.0
        solved_flags.append(solved)

        ep_data = {
            "observations": _stack_list(episode_obs),
            "actions": _stack_list([np.asarray(a, dtype=np.int64) for a in episode_actions]),
            "rewards": np.asarray(episode_rewards, dtype=np.float32),
            "hs": _stack_list(episode_hs),
            "episode_return": np.asarray([ep_return], dtype=np.float32),
            "solved_heuristic_return_gt_0": np.asarray([int(solved)], dtype=np.int64),
        }
        if args.include_tree_reps:
            ep_data["tree_reps"] = _stack_list(episode_tree_reps)

        ep_path = outdir / f"episode_{episodes_written:03d}.npz"
        np.savez_compressed(ep_path, **ep_data)

        episodes_written += 1
        print(
            f"[{episodes_written}/{args.episodes}] return={ep_return:.3f} "
            f"solved(heuristic)={solved} steps={len(episode_rewards)} file={ep_path.name}"
        )

        episode_obs = []
        episode_actions = []
        episode_rewards = []
        episode_hs = []
        episode_tree_reps = []
        real_steps_in_ep = 0

    summary = {
        "checkpoint_dir": str(ckpdir),
        "episodes": int(args.episodes),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "std_return": float(np.std(returns)) if returns else 0.0,
        "solved_rate_return_gt_0": float(np.mean(solved_flags)) if solved_flags else 0.0,
    }
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Summary:", json.dumps(summary, indent=2))

    env.close()


if __name__ == "__main__":
    main()
