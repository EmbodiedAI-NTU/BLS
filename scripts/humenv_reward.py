import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import dataclasses
import json
import time
import typing as tp
from pathlib import Path

import gymnasium.wrappers as gymw
import h5py
import numpy as np
import torch
import tyro

import humenv
from humenv import STANDARD_TASKS, make_humenv
from humenv.bench.gym_utils.rollouts import rollout
from humenv.env import make_from_name
from bls import BLSSearchConfig, bls_candidates
from fb_cpr.huggingface import FBcprModel
from fb_cpr.wrappers.humenvbench import relabel

_EXPERT_JSON = Path(humenv.__file__).parent / "bench" / "assets" / "expert_performance.json"
with _EXPERT_JSON.open() as _f:
    EXPERT = {k: v["expert_performance"] for k, v in json.load(_f)["tasks"].items()}


@dataclasses.dataclass
class Args(BLSSearchConfig):
    checkpoint: str = "data/metamotivo/metamotivo-S-1"
    buffer: str = ""
    device: str = "cuda"
    tasks: tp.Tuple[str, ...] = ()
    task_idx: int = -1
    seed: int = 0
    result_json: str = ""

    num_bins: int = 20
    bin_mode: str = "width"
    min_goal_count: int = 32
    num_inference_samples: int = 50_000
    shift_reward: float = 0.0

    anchor: str = "ls"

    num_envs: int = 50
    screen_episodes: int = 50
    confirm_episodes: int = 100
    state_init: str = "Fall"
    relabel_workers: int = 16


def quantize_goal_mask(rewards: np.ndarray, num_bins: int, min_goal_count: int, mode: str):
    r = np.asarray(rewards).reshape(-1)
    rmin, rmax = float(r.min()), float(r.max())
    info = {
        "reward_min": rmin,
        "reward_max": rmax,
        "reward_mean": float(r.mean()),
        "num_bins": num_bins,
        "bin_mode": mode,
    }
    if rmax - rmin < 1e-9:
        info["degenerate"] = True
        return None, info

    if mode == "width":
        edges = np.linspace(rmin, rmax, num_bins + 1)[1:-1]
    elif mode == "quantile":
        edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, num_bins + 1)[1:-1]))
    else:
        raise ValueError(f"unknown bin_mode {mode}")

    bin_idx = np.digitize(r, edges)
    top = int(bin_idx.max())
    k = top
    mask = bin_idx >= k
    while int(mask.sum()) < min_goal_count and k > 0:
        cand = bin_idx >= (k - 1)
        if int((~cand).sum()) == 0:
            break
        k -= 1
        mask = cand

    if int((~mask).sum()) == 0:
        uniq = np.unique(r)
        thr = uniq[1]
        for t in uniq[:0:-1]:
            if int((r >= t).sum()) >= min_goal_count:
                thr = t
                break
        mask = r >= thr
        info["fallback_value_threshold"] = True

    info.update(
        {
            "bins_effective": int(len(edges) + 1),
            "bins_merged": int(top - k + 1),
            "goal_threshold": float(r[mask].min()),
            "goal_count": int(mask.sum()),
            "neg_count": int((~mask).sum()),
            "degenerate": False,
        }
    )
    return mask, info


@dataclasses.dataclass
class ZAgent:
    model: tp.Any
    device: str

    def act(self, obs, z):
        o = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.device)
        return self.model.act(o, z, mean=True).cpu().numpy()


def roll(env, agent: ZAgent, z: torch.Tensor, num_episodes: int, num_envs: int) -> float:
    ctx = z.reshape(1, -1).repeat(num_envs, 1)
    stats, _ = rollout(env, agent=agent, num_episodes=num_episodes, ctx=ctx)
    return float(np.mean(stats["reward"]))


def load_batch(
    buffer_path: str, n: int, seed: int, keys=("action", "next_observation", "next_qpos", "next_qvel")
) -> dict:
    with h5py.File(buffer_path, "r") as f:
        total = f["action"].shape[0]
        n = min(n, total)
        idx = np.sort(np.random.default_rng(seed).choice(total, n, replace=False))
        return {k: f[k][idx] for k in keys}


def run_task(args: Args, model, batch, relabel_env, eval_env, agent, task: str) -> dict:
    t0 = time.time()
    rewards = relabel(
        relabel_env,
        qpos=batch["next_qpos"],
        qvel=batch["next_qvel"],
        action=batch["action"],
        reward_fn=make_from_name(task),
        max_workers=args.relabel_workers,
    ).reshape(-1)
    t_relabel = time.time() - t0

    mask_np, qinfo = quantize_goal_mask(rewards, args.num_bins, args.min_goal_count, args.bin_mode)
    next_obs = torch.tensor(batch["next_observation"], dtype=torch.float32, device=args.device)

    if mask_np is not None and (int(mask_np.sum()) == 0 or int((~mask_np).sum()) == 0):
        qinfo["degenerate_partition"] = True
        mask_np = None

    expert = EXPERT.get(f"{task}-v2")
    if mask_np is None:
        r = torch.tensor(rewards.reshape(-1, 1), dtype=torch.float32, device=args.device) + args.shift_reward
        z = model.reward_wr_inference(next_obs=next_obs, reward=r).reshape(-1)
        score = roll(eval_env, agent, z, args.confirm_episodes, args.num_envs)
        print(f"  [{task}] fallback=no_reward_variation wr={score:.1f}", flush=True)
        return {
            "task": task,
            "fallback": "no_reward_variation",
            "quantize": qinfo,
            "expert": expert,
            "wr": score,
            "ls": score,
            "psig": score,
            "bls": score,
            "best": "wr",
        }

    goal_mask = torch.from_numpy(mask_np).to(args.device)
    with torch.no_grad():
        phi = model.backward_map(next_obs)
        phi_goal, phi_neg = phi[goal_mask], phi[~goal_mask]

    r = torch.tensor(rewards.reshape(-1, 1), dtype=torch.float32, device=args.device) + args.shift_reward
    zs = {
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
    screen = {name: roll(eval_env, agent, z, args.screen_episodes, args.num_envs) for name, z in zs.items()}
    best = max((n for n in zs if n.startswith("bls_")), key=lambda n: screen[n])
    confirm = {
        n: roll(eval_env, agent, zs[n], args.confirm_episodes, args.num_envs) for n in ["wr", "ls", "psig", best]
    }
    t_roll = time.time() - t0

    res = {
        "task": task,
        "fallback": None,
        "quantize": qinfo,
        "best": best,
        "screen": screen,
        "confirm": confirm,
        "diagnostics": diagnostics,
        "expert": expert,
        "wr": confirm["wr"],
        "ls": confirm["ls"],
        "psig": confirm["psig"],
        "bls": confirm[best],
        "timing": {"relabel": t_relabel, "bls": t_bls, "rollout": t_roll},
    }
    d = diagnostics[best]
    norm = f" | norm bls={res['bls'] / expert:.3f}" if expert else ""
    print(
        f"  [{task}] wr={res['wr']:.1f} ls={res['ls']:.1f} psig={res['psig']:.1f} bls[{best}]={res['bls']:.1f}{norm}\n"
        f"      goals={qinfo['goal_count']} (thr={qinfo['goal_threshold']:.4f}, "
        f"merged {qinfo['bins_merged']}/{qinfo['bins_effective']} bins, r in "
        f"[{qinfo['reward_min']:.3f},{qinfo['reward_max']:.3f}]) | "
        f"margin {d['margin_anchor']:.2f}->{d['margin']:.2f} cos={d['cos_anchor']:.2f} | "
        f"{t_relabel:.0f}s relabel {t_bls:.0f}s bls {t_roll:.0f}s roll",
        flush=True,
    )
    return res


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    buffer_path = args.buffer or str(Path(args.checkpoint) / "data" / "buffer_inference_500000.hdf5")
    tasks = list(args.tasks) or list(STANDARD_TASKS)
    if args.task_idx >= 0:
        tasks = [tasks[args.task_idx]]

    print(f"checkpoint : {args.checkpoint}")
    print(f"buffer     : {buffer_path}")
    print(f"tasks      : {len(tasks)}")
    print(f"quantize   : K={args.num_bins} mode={args.bin_mode} min_goals={args.min_goal_count}")
    grid = f"lambdas={args.lams}" if args.mode == "lambda_grid" else f"target_similarities={args.target_similarities}"
    print(f"BLS: mode={args.mode} anchor={args.anchor} taus={args.taus} {grid}", flush=True)

    model = FBcprModel.from_pretrained(args.checkpoint).to(args.device)
    model.eval()
    batch = load_batch(buffer_path, args.num_inference_samples, args.seed)
    print(f"loaded {batch['action'].shape[0]} transitions | z_dim={model.cfg.archi.z_dim}", flush=True)

    relabel_env, _ = make_humenv(num_envs=1, state_init="Default")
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
        for task in tasks:
            eval_env.call("set_task", task)
            results.append(run_task(args, model, batch, relabel_env, eval_env, agent, task))
            if args.result_json:
                Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
                with open(args.result_json, "w") as f:
                    json.dump({"args": dataclasses.asdict(args), "results": results}, f, indent=2)
    finally:
        eval_env.close()
        relabel_env.close()
        if mp_info is not None:
            mp_info["manager"].shutdown()

    if len(results) > 1:
        print("\n==== mean over tasks ====")
        for k in ["wr", "ls", "psig", "bls"]:
            raw = np.mean([r[k] for r in results])
            has_exp = [r for r in results if r.get("expert")]
            nrm = np.mean([r[k] / r["expert"] for r in has_exp]) if has_exp else float("nan")
            print(f"  {k:5s} raw={raw:7.2f}  normalized={nrm:.4f}  (n={len(results)})")
    if args.result_json:
        print(f"wrote {args.result_json}")


if __name__ == "__main__":
    main(tyro.cli(Args))
