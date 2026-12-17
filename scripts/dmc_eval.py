import dataclasses
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import tyro

from bls import BLSSearchConfig, bls_candidates
from scripts import evaluation


@dataclasses.dataclass
class Args(BLSSearchConfig):
    checkpoint: str
    agent_type: str = "hilp_base"
    env_type: str = "dmc"
    domain: str = "walker"
    data_path: str = "data"
    device: str = "cuda"
    task_idx: int = -1
    n_states: int = 10_000

    load_n_episodes: int = 5_000

    buffer_type: str = "parallel"
    num_workers: int = 8
    shift_reward: float = 1.0
    goal_quantile: float = 0.1
    eval_episodes: int = 50
    screen_episodes: int = 10
    seed: int = 0

    result_json: str = ""

    methods: tuple[str, ...] = ("ls", "bls")


def screen_bls(model, phi_goal, phi_neg, phi_fit, z_anchor, env, args, metric="success"):
    candidates, _ = bls_candidates(model, phi_goal, phi_neg, phi_fit, z_anchor, args)
    scores = {n: evaluation.roll(env, model, z, args.screen_episodes, metric) for n, z in candidates.items()}
    best = max(scores, key=scores.get)
    return candidates[best], best, scores


def run_task(args, model, batch, task, metric="success"):
    next_obs = batch["next"]["observation"].to(args.device)
    env_cfg = evaluation.env_config(args.domain, task, env_type=args.env_type)
    env, _ = env_cfg.build()

    rewards = evaluation.batch_rewards(batch, env_cfg, task, args.domain, args.env_type)
    if rewards is None:
        env.close()
        return None

    r_shifted = rewards + args.shift_reward if args.env_type == "ogbench" else rewards
    r_true = torch.tensor(r_shifted, dtype=torch.float32, device=args.device)

    with torch.no_grad():
        phi = evaluation.features(model, next_obs)

    is_goal = rewards >= np.quantile(rewards, 1.0 - args.goal_quantile)
    if is_goal.all():
        is_goal = rewards >= rewards.max() - evaluation.GOAL_EPS
    degenerate = bool(is_goal.all())
    goal_count = int(is_goal.sum())

    phi_goal = phi[torch.from_numpy(is_goal)]
    phi_neg = phi[torch.from_numpy(~is_goal)]

    z_ls = model.reward_inference(next_obs=next_obs, reward=r_true.reshape(-1, 1)).reshape(-1)

    want = set(args.methods)
    nan = float("nan")
    z_bls, best, screen_scores = None, "", {}

    if "bls" in want and degenerate:
        z_bls, best = z_ls, "fallback_no_negatives"
    elif "bls" in want:
        z_bls, best, screen_scores = screen_bls(model, phi_goal, phi_neg, phi, z_ls, env, args, metric)

    ret_ls = evaluation.roll(env, model, z_ls, args.eval_episodes, metric) if "ls" in want else nan
    ret_bls = ret_ls if degenerate else nan
    if not degenerate and z_bls is not None:
        ret_bls = evaluation.roll(env, model, z_bls, args.eval_episodes, metric)
    env.close()

    cos_anchor = float(torch.cosine_similarity(z_bls.reshape(1, -1), z_ls.reshape(1, -1))) if z_bls is not None else nan

    print(f"  OLS: {metric}={ret_ls:.2f}", flush=True)
    print(f"  BLS: {metric}={ret_bls:.2f}  cos={cos_anchor:.3f}  best={best}", flush=True)
    print(flush=True)

    return {
        "task": task,
        "goal_count": goal_count,
        "goal_quantile": args.goal_quantile,
        "screen": screen_scores,
        "ls": ret_ls,
        "bls": ret_bls,
        "cos_anchor": cos_anchor,
        "best": best,
        "metric": metric,
        "degenerate": degenerate,
    }


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Domain: {args.domain}  Agent: {args.agent_type}  Env: {args.env_type}", flush=True)
    print(f"Eval: {args.eval_episodes} ep  Screen: {args.screen_episodes} ep", flush=True)
    agent = evaluation.load_agent(args.agent_type, args.checkpoint, args.device)
    model = agent._model
    rb = evaluation.build_buffer(
        args.domain,
        args.data_path,
        env_type=args.env_type,
        obs_type="state",
        buffer_type=args.buffer_type,
        load_n_episodes=args.load_n_episodes,
        num_workers=args.num_workers,
        batch_size=args.n_states,
    )
    batch = rb["train"].sample(args.n_states)

    tasks = evaluation.all_tasks(args.domain, args.env_type)
    if args.task_idx >= 0:
        tasks = [tasks[args.task_idx]]

    metric = "reward" if args.env_type == "dmc" else "success"
    print(f"Metric: {metric}  Tasks: {len(tasks)}\n", flush=True)

    results = []
    for task in tasks:
        res = run_task(args, model, batch, task, metric)
        if res is not None:
            results.append(res)

    if len(results) > 1:
        print(f"==== Mean over {len(results)} tasks ====", flush=True)
        for name in ["ls", "bls"]:
            vals = [r[name] for r in results]
            print(f"  {name:12s}: {np.mean(vals):.3f}  [{' '.join(f'{v:.2f}' for v in vals)}]", flush=True)

    if args.result_json:
        os.makedirs(os.path.dirname(args.result_json) or ".", exist_ok=True)
        with open(args.result_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved to {args.result_json}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
