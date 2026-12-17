import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import dataclasses
import json
import time
import typing as tp
from pathlib import Path

import gymnasium.wrappers as gymw
import numpy as np
import torch
import tyro

from humenv import make_humenv
from humenv.bench.gym_utils.rollouts import rollout
from humenv.bench.utils.metrics import get_episode_goal_stats
from bls import BLSSearchConfig, bls_candidates
from fb_cpr.huggingface import FBcprModel
from scripts.humenv_reward import ZAgent, load_batch


@dataclasses.dataclass
class Args(BLSSearchConfig):
    checkpoint: str = "data/metamotivo/metamotivo-S-1"
    buffer: str = ""
    goals_json: str = "data/goals.json"
    device: str = "cuda"
    goals: tp.Tuple[str, ...] = ()
    goal_idx: int = -1
    seed: int = 0
    result_json: str = ""

    goal_quantile: float = 0.002
    min_goal_count: int = 32
    num_inference_samples: int = 50_000
    prox_bound: float = 2.0
    prox_margin: float = 2.0

    anchor: str = "bg"

    num_envs: int = 50
    screen_episodes: int = 50
    confirm_episodes: int = 100
    state_init: str = "Default"
    screen_metric: str = "proximity"


BASELINES = ["bg", "wr", "ls", "psig"]


def goal_stats(env, agent: ZAgent, z: torch.Tensor, goal_pose: np.ndarray, num_episodes: int, num_envs: int) -> dict:
    ctx = z.reshape(1, -1).repeat(num_envs, 1)
    _, episodes = rollout(env, agent=agent, num_episodes=num_episodes, ctx=ctx)
    for ep in episodes:
        ep["goal"] = goal_pose
    st = get_episode_goal_stats(episodes, device="cpu")
    return {k: float(np.mean(st[k])) for k in ["success", "proximity", "distance"]}


def run_goal(args: Args, model, next_obs, phi, agent, eval_env, name: str, pose: dict) -> dict:
    goal_obs = torch.tensor(np.asarray(pose["observation"], dtype=np.float32), device=args.device)
    goal_np = np.asarray(pose["observation"], dtype=np.float32)

    with torch.no_grad():
        dist = torch.norm(next_obs[:, :214] - goal_obs[:214], dim=-1)
        prox = ((args.prox_bound + args.prox_margin - dist) / args.prox_margin).clamp(0.0, 1.0)
    dist_np = dist.cpu().numpy()

    n_goal = max(args.min_goal_count, int(round(args.goal_quantile * dist.shape[0])))
    order = np.argsort(dist_np, kind="stable")
    mask_np = np.zeros(dist.shape[0], dtype=bool)
    mask_np[order[:n_goal]] = True
    goal_mask = torch.from_numpy(mask_np).to(args.device)
    qinfo = {
        "goal_count": int(n_goal),
        "dist_min": float(dist_np.min()),
        "dist_goal_max": float(dist_np[order[n_goal - 1]]),
        "dist_median": float(np.median(dist_np)),
        "prox_pos": int((prox > 0).sum().item()),
    }

    with torch.no_grad():
        phi_goal, phi_neg = phi[goal_mask], phi[~goal_mask]

    r = prox.reshape(-1, 1)
    zs = {
        "bg": model.goal_inference(next_obs=goal_obs.reshape(1, -1)).reshape(-1),
        "wr": model.reward_wr_inference(next_obs=next_obs, reward=r).reshape(-1),
        "ls": model.reward_inference(next_obs=next_obs, reward=r).reshape(-1),
        "psig": model.project_z(phi_goal.mean(dim=0)).reshape(-1),
    }
    z_anchor = zs[args.anchor]

    t0 = time.time()
    candidates, diagnostics = bls_candidates(model, phi_goal, phi_neg, phi, z_anchor, args)
    zs.update(candidates)
    t_bls = time.time() - t0

    t0 = time.time()
    screen = {n: goal_stats(eval_env, agent, z, goal_np, args.screen_episodes, args.num_envs) for n, z in zs.items()}
    best = max((n for n in zs if n.startswith("bls_")), key=lambda n: screen[n][args.screen_metric])
    confirm = {
        n: goal_stats(eval_env, agent, zs[n], goal_np, args.confirm_episodes, args.num_envs) for n in BASELINES + [best]
    }
    t_roll = time.time() - t0

    res = {
        "goal": name,
        "quantize": qinfo,
        "best": best,
        "screen": screen,
        "confirm": confirm,
        "diagnostics": diagnostics,
        "timing": {"bls": t_bls, "rollout": t_roll},
    }
    for n in BASELINES:
        res[n] = confirm[n]
    res["bls"] = confirm[best]
    d = diagnostics[best]
    line = " ".join(f"{n}={confirm[n]['success']:.2f}/{confirm[n]['proximity']:.2f}" for n in BASELINES)
    print(
        f"  [{name}] {line} bls[{best}]={res['bls']['success']:.2f}/{res['bls']['proximity']:.2f}\n"
        f"      goals={n_goal} (dist [{qinfo['dist_min']:.2f},{qinfo['dist_goal_max']:.2f}] "
        f"med={qinfo['dist_median']:.2f}, prox>0: {qinfo['prox_pos']}) | "
        f"margin {d['margin_anchor']:.2f}->{d['margin']:.2f} cos={d['cos_anchor']:.2f} | "
        f"{t_bls:.0f}s bls {t_roll:.0f}s roll",
        flush=True,
    )
    return res


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    buffer_path = args.buffer or str(Path(args.checkpoint) / "data" / "buffer_inference_500000.hdf5")
    with open(args.goals_json) as f:
        goals = json.load(f)
    names = list(args.goals) or list(goals)
    if args.goal_idx >= 0:
        names = [names[args.goal_idx]]

    print(f"checkpoint : {args.checkpoint}")
    print(f"buffer     : {buffer_path}")
    print(f"goals      : {len(names)}")
    print(f"goal set   : top {args.goal_quantile:.4f} quantile by bench distance, min {args.min_goal_count}")
    grid = f"lambdas={args.lams}" if args.mode == "lambda_grid" else f"target_similarities={args.target_similarities}"
    print(f"BLS: mode={args.mode} anchor={args.anchor} taus={args.taus} {grid}", flush=True)

    model = FBcprModel.from_pretrained(args.checkpoint).to(args.device)
    model.eval()
    batch = load_batch(buffer_path, args.num_inference_samples, args.seed, ("next_observation",))
    next_obs = torch.tensor(batch["next_observation"], dtype=torch.float32, device=args.device)
    with torch.no_grad():
        phi = model.backward_map(next_obs)
    print(f"loaded {next_obs.shape[0]} transitions | z_dim={model.cfg.archi.z_dim}", flush=True)

    eval_env, mp_info = make_humenv(
        num_envs=args.num_envs,
        vectorization_mode="async",
        wrappers=[gymw.FlattenObservation],
        state_init=args.state_init,
        task=None,
    )
    agent = ZAgent(model=model, device=args.device)

    results = []
    try:
        for name in names:
            results.append(run_goal(args, model, next_obs, phi, agent, eval_env, name, goals[name]))
            if args.result_json:
                Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
                with open(args.result_json, "w") as f:
                    json.dump({"args": dataclasses.asdict(args), "results": results}, f, indent=2)
    finally:
        eval_env.close()
        if mp_info is not None:
            mp_info["manager"].shutdown()

    if len(results) > 1:
        print("\n==== mean over goals ====")
        for k in BASELINES + ["bls"]:
            for m in ["success", "proximity", "distance"]:
                v = np.mean([r[k][m] for r in results])
                print(f"  {k:5s} {m:9s} {v:.4f}", end="")
            print(f"  (n={len(results)})")
    if args.result_json:
        print(f"wrote {args.result_json}")


if __name__ == "__main__":
    main(tyro.cli(Args))
