import dataclasses
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import tyro

from bls import BLSSearchConfig, bls_candidates
from scripts import evaluation


def z_margin_stats(z, phi_g, phi_neg, gamma=0.99):
    with torch.no_grad():
        goal_proj = float(phi_g @ z)
        neg_proj = (phi_neg @ z).max().item()
    if abs(goal_proj) < 1e-10:
        return {"projection_ratio": float("inf"), "delta_max": 0.0, "goal_proj": goal_proj, "neg_max_proj": neg_proj}
    projection_ratio = neg_proj / goal_proj
    delta_max = np.log(projection_ratio) / np.log(gamma) if projection_ratio > 0 else float("inf")
    return {
        "projection_ratio": projection_ratio,
        "delta_max": delta_max,
        "goal_proj": goal_proj,
        "neg_max_proj": neg_proj,
    }


@dataclasses.dataclass
class Args(BLSSearchConfig):
    checkpoint: str
    agent: str = "hilp"
    data_path: str = "data"
    domain: str = "antmaze-large-navigate-v0"
    device: str = "cuda"
    buffer_device: str = "cpu"
    task_idx: int = -1
    obs_type: str = "state"

    buffer_type: str = "parallel"
    frame_stack: int = 1
    screen_episodes: int = 10
    confirm_episodes: int = 50
    num_inference_samples: int = 10_000
    load_n_episodes: int = 1_000
    num_workers: int = 8
    shift_reward: float = 1.0
    seed: int = 0
    result_json: str = ""

    min_goal_count: int = 32
    max_extra_batches: int = 10


def _collect_goal_obs(args, rb, relabel, rmax, have):
    extra, used, got = [], 0, have
    while got < args.min_goal_count and used < args.max_extra_batches:
        b = rb["train"].sample(args.num_inference_samples)
        rr = relabel(b["next"]["physics"].cpu().numpy(), b["action"].cpu().numpy()).reshape(-1)
        m = torch.from_numpy(rr >= rmax - evaluation.GOAL_EPS)
        if bool(m.any()):
            extra.append(b["next"]["observation"][m].to(args.device))
            got += int(m.sum())
        used += 1
    return extra, used


def _fallback(args, model, env_cfg, task, z_ls, reason, goal_count=0):
    eval_env, _ = env_cfg.model_copy(update={"task": task}).build()
    s = evaluation.roll(eval_env, model, z_ls, args.confirm_episodes)
    eval_env.close()
    print(f"  [{task.split('singletask-')[-1]}] fallback={reason} ls={s:.3f}", flush=True)

    return {"task": task, "fallback": reason, "goal_count": goal_count, "ls": s, "bls": s, "best": None}


def run_task(args, model, rb, env_cfg, task):
    relabel = env_cfg.model_copy(update={"task": task}).get_relabel_fn(task)
    batch = rb["train"].sample(args.num_inference_samples)
    rewards_raw = relabel(batch["next"]["physics"].cpu().numpy(), batch["action"].cpu().numpy()).reshape(-1)
    next_obs = batch["next"]["observation"].to(args.device)
    rewards = torch.tensor(rewards_raw, dtype=torch.float32, device=args.device)

    z_ls = model.reward_inference(next_obs=next_obs, reward=(rewards + args.shift_reward).reshape(-1, 1)).reshape(-1)

    rmax, rmin = float(rewards_raw.max()), float(rewards_raw.min())
    if rmax - rmin < evaluation.GOAL_EPS:
        return _fallback(args, model, env_cfg, task, z_ls, "no_reward_variation")

    goal_mask = torch.from_numpy(rewards_raw >= rmax - evaluation.GOAL_EPS).to(args.device)
    obs_goal = next_obs[goal_mask]
    extra, extra_used = [], 0
    if obs_goal.shape[0] < args.min_goal_count:
        extra, extra_used = _collect_goal_obs(args, rb, relabel, rmax, obs_goal.shape[0])
    goal_count = obs_goal.shape[0] + sum(e.shape[0] for e in extra)
    if goal_count < args.min_goal_count:
        return _fallback(args, model, env_cfg, task, z_ls, "goal_count_short", goal_count)

    with torch.no_grad():
        phi = evaluation.features(model, next_obs)
        phi_goal = phi[goal_mask]
        is_fb = hasattr(model, "backward_map") and not hasattr(model, "psi")
        if extra:
            if is_fb:
                # Decode extra goals in the coordinates of the original batch.
                decoder_metric = phi.double().T @ phi.double()
                extra_features = [(model.backward_map(e).double() @ decoder_metric).to(phi) for e in extra]
            else:
                extra_features = [evaluation.features(model, e) for e in extra]
            phi_goal = torch.cat([phi_goal] + extra_features, dim=0)
        phi_neg = phi[~goal_mask]
    phi_g_mean = phi_goal.mean(dim=0)
    candidates, diagnostics = bls_candidates(model, phi_goal, phi_neg, phi, z_ls, args)
    zs = {"ls": z_ls, **candidates}

    short = task.split("singletask-")[-1]
    eval_env, _ = env_cfg.model_copy(update={"task": task}).build()
    screen = {name: evaluation.roll(eval_env, model, z, args.screen_episodes) for name, z in zs.items()}
    print(f"  [{short}] screened {len(zs)} zs @ {args.screen_episodes}ep", flush=True)

    best = max((n for n in zs if n.startswith("bls_")), key=lambda n: screen[n])

    confirm_names = ["ls", best]
    confirm = {name: evaluation.roll(eval_env, model, zs[name], args.confirm_episodes) for name in confirm_names}
    eval_env.close()

    margin_stats = {name: z_margin_stats(zs[name], phi_g_mean, phi_neg) for name in confirm_names}

    res = {
        "task": task,
        "fallback": None,
        "goal_count": int(goal_count),
        "extra_batches": extra_used,
        "best": best,
        "screen": screen,
        "confirm": confirm,
        "diagnostics": diagnostics,
        "margin_stats": margin_stats,
        "ls": confirm["ls"],
        "bls": confirm[best],
        "reward_decoder": "fb_pseudoinverse" if is_fb else "task_features",
    }
    parts = []
    for name in confirm_names:
        ms = margin_stats[name]
        label = name if name == "ls" else f"bls[{name}]"
        parts.append(
            f"{label}={confirm[name]:.3f} projection_ratio={ms['projection_ratio']:.3f} dmax={ms['delta_max']:.1f}"
        )
    print(f"  [{short}] {' | '.join(parts)}  goals={goal_count}", flush=True)
    return res


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = evaluation.load_agent(args.agent, args.checkpoint, args.device)._model

    rb = evaluation.build_buffer(
        args.domain,
        args.data_path,
        obs_type=args.obs_type,
        buffer_type=args.buffer_type,
        load_n_episodes=args.load_n_episodes,
        num_workers=args.num_workers,
        batch_size=args.num_inference_samples,
        frame_stack=args.frame_stack,
        buffer_device=args.buffer_device,
    )

    env_cfg = evaluation.env_config(
        args.domain, evaluation.all_tasks(args.domain)[0], obs_type=args.obs_type, frame_stack=args.frame_stack
    )
    tasks = evaluation.all_tasks(args.domain)
    tasks = [tasks[args.task_idx]] if args.task_idx >= 0 else tasks

    results = [run_task(args, model, rb, env_cfg, task) for task in tasks]
    if args.result_json:
        os.makedirs(os.path.dirname(args.result_json) or ".", exist_ok=True)
        with open(args.result_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"wrote {args.result_json}", flush=True)

    if len(results) > 1:
        ls = np.mean([r["ls"] for r in results])
        bls = np.mean([r["bls"] for r in results])
        print(f"\n==== mean over tasks ====  ls={ls:.3f}  bls={bls:.3f}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
