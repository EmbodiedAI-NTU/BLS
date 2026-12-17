import dataclasses
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import tyro

from bls import BLSConfig, bls_optimize
from scripts import evaluation


@dataclasses.dataclass
class Args:
    checkpoint: str
    agent: str
    domain: str
    env_type: str = "ogbench"
    data_path: str = "data"
    buffer_type: str = "parallel"
    load_n_episodes: int = 1000
    num_inference_samples: int = 10_000
    shift_reward: float = 1.0
    goal_quantile: float = 0.1
    min_goal_count: int = 32
    tau: float = 0.05
    lams: tuple[float, ...] = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
    bls_steps: int = 500
    bls_lr: float = 0.03
    eval_episodes: int = 25
    seed: int = 0
    device: str = "cuda"
    result_json: str = ""


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    agent = evaluation.load_agent(args.agent, args.checkpoint, args.device)
    model = agent._model
    rb = evaluation.build_buffer(
        args.domain,
        args.data_path,
        env_type=args.env_type,
        buffer_type=args.buffer_type,
        load_n_episodes=args.load_n_episodes,
        batch_size=args.num_inference_samples,
    )
    metric = "success" if args.env_type == "ogbench" else "reward"
    rows = []
    for task in evaluation.all_tasks(args.domain, args.env_type):
        env_cfg = evaluation.env_config(args.domain, task, env_type=args.env_type)
        batch = rb["train"].sample(args.num_inference_samples)
        rewards = evaluation.batch_rewards(batch, env_cfg, task, args.domain, args.env_type)
        if rewards is None:
            continue
        next_obs = batch["next"]["observation"].to(args.device)
        shift = args.shift_reward if args.env_type == "ogbench" else 0.0
        z_ls = evaluation.z_ls(model, next_obs, rewards, shift=shift)
        split = "max" if args.env_type == "ogbench" else "quantile"
        mask, thr = evaluation.goal_mask(rewards, split=split, quantile=args.goal_quantile)
        if mask.all():
            mask = rewards >= rewards.max() - evaluation.GOAL_EPS
        goal_count = int(mask.sum())
        short = task.split("singletask-")[-1] if "singletask" in task else task
        if goal_count < args.min_goal_count or bool(mask.all()):
            print(f"[{short}] SKIP goal_count={goal_count}", flush=True)
            rows.append({"task": task, "skip": f"goal_count={goal_count}"})
            continue
        with torch.no_grad():
            phi = evaluation.features(model, next_obs)
        phi_goal, phi_neg = phi[torch.from_numpy(mask)], phi[torch.from_numpy(~mask)]

        env, _ = env_cfg.build()
        ls_score = evaluation.roll(env, model, z_ls, args.eval_episodes, metric)
        lam_rows = {}
        for lam in args.lams:
            cfg = BLSConfig(tau=args.tau, lam=lam, steps=args.bls_steps, lr=args.bls_lr)
            z, diagnostics = bls_optimize(model, phi_goal, phi_neg, phi, z_ls, cfg)
            lam_rows[str(lam)] = {
                "score": evaluation.roll(env, model, z, args.eval_episodes, metric),
                "cos_anchor": diagnostics["cos_anchor"],
            }
        env.close()
        print(
            f"[{short}] ls={ls_score:.2f} | "
            + " ".join(f"l{lam}={v['score']:.2f}(c{v['cos_anchor']:.2f})" for lam, v in lam_rows.items()),
            flush=True,
        )
        rows.append({"task": task, "ls": ls_score, "goal_count": goal_count, "tau": args.tau, "lams": lam_rows})

    if args.result_json:
        os.makedirs(os.path.dirname(args.result_json) or ".", exist_ok=True)
        json.dump({"args": dataclasses.asdict(args), "results": rows}, open(args.result_json, "w"), indent=1)
        print(f"wrote {args.result_json}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
