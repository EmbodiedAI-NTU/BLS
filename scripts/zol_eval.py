import dataclasses
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn.functional as F
import tyro

from metamotivo.envs.ogbench import ALL_TASKS
from bls import BLSSearchConfig, bls_candidates
from scripts import evaluation
from scripts.ogbench_eval import _collect_goal_obs


@dataclasses.dataclass
class Args(BLSSearchConfig):
    checkpoint: str
    data_path: str = "data"
    domain: str = "antmaze-large-navigate-v0"
    device: str = "cuda"
    task_idx: int = -1
    num_inference_samples: int = 50_000
    load_n_episodes: int = 1_000
    num_workers: int = 8

    buffer_type: str = "parallel"
    shift_reward: float = 1.0
    eval_episodes: int = 100
    seed: int = 0
    result_json: str = "results/zol_fb_antmaze-large-navigate-v0.json"

    zol_lr: float = 3e-3
    zol_steps: int = 500
    zol_n_mu: int = 512
    zol_chi2_coef: float = 0.01
    zol_trust_l2_coef: float = 0.001

    bls_on_zol: bool = False
    screen_episodes: int = 10
    min_goal_count: int = 32
    max_extra_batches: int = 10
    zol_weight_clip: float = 20.0
    zol_center_rewards: bool = True
    zol_mu_source: str = "init"
    zol_use_exp_weights: bool = True
    zol_weight_temp: float = 1.0
    zol_mu_reward_top_frac: float = 0.05
    zol_self_normalized_obj: bool = True
    zol_j_scale: float = 1.0


def collect_initial_obs(env, n_init, device):
    obs_list = []
    for _ in range(n_init):
        obs, _ = env.reset()
        obs_t = torch.as_tensor(
            np.asarray(obs, dtype=np.float32).ravel(), dtype=torch.float32, device=device
        ).unsqueeze(0)
        obs_list.append(obs_t)
    return torch.cat(obs_list, dim=0)


def estimate_mu_pi_z(model, obs_tensor, z):
    N = obs_tensor.shape[0]
    if z.ndim == 1:
        z = z.unsqueeze(0)
    z_proj = model.project_z(z)
    z_batch = z_proj.expand(N, -1)

    with torch.no_grad():
        norm_obs = model._obs_normalizer(obs_tensor)
        enc_fw = model._fw_encoder(norm_obs)
        left = model._left_encoder(enc_fw)
        actor_in = enc_fw if not model.cfg.actor_encode_obs else left
        noises = torch.zeros((N, model.action_dim), device=z.device, dtype=z.dtype)
        actions = model._actor(actor_in, z_batch, noises)

    F_out = model._forward_map(left, z_batch, actions)
    if F_out.ndim == 3:
        F_out = F_out.mean(0)
    return F_out.mean(dim=0)


def zol_latent_search(model, env, batch_obs, rewards, initial_z, args: Args):
    device = args.device
    gamma = 0.99

    batch_obs = batch_obs.to(device)
    rewards = rewards.to(device).to(torch.float32)

    with torch.no_grad():
        norm_obs = model._obs_normalizer(batch_obs)
        enc_bw = model._bw_encoder(norm_obs)
        B_s = model._backward_map(enc_bw)

    if args.zol_mu_source == "init":
        mu_obs = collect_initial_obs(env, args.zol_n_mu, device)
    elif args.zol_mu_source == "batch":
        N = batch_obs.shape[0]
        idx = torch.randint(0, N, (args.zol_n_mu,), device=device)
        mu_obs = batch_obs[idx]
    else:
        mu_obs = collect_initial_obs(env, args.zol_n_mu, device)

    if args.zol_mu_reward_top_frac > 0:
        N = batch_obs.shape[0]
        k = max(1, int(args.zol_mu_reward_top_frac * N))
        top_idx = torch.topk(rewards, k=k, largest=True).indices
        m = min(top_idx.shape[0], max(1, args.zol_n_mu // 4))
        pick = top_idx[torch.randint(0, top_idx.shape[0], (m,), device=device)]
        mu_obs = torch.cat([mu_obs, batch_obs[pick]], dim=0)

    initial_z_device = initial_z.clone().detach().to(device)
    z0_proj = model.project_z(initial_z_device.unsqueeze(0)).squeeze(0).detach()

    def compute_weights(z_eval):
        z_eval_d = z_eval.detach() if not z_eval.requires_grad else z_eval
        z_proj = model.project_z(z_eval_d.unsqueeze(0)).squeeze(0)

        mu_pi_z = estimate_mu_pi_z(model, mu_obs, z_proj)
        if mu_pi_z.ndim == 1:
            mu_col = mu_pi_z.unsqueeze(1)
        else:
            mu_col = mu_pi_z.mean(dim=0, keepdim=True).T

        logit = args.zol_j_scale * (1.0 - gamma) * torch.matmul(B_s, mu_col).squeeze(1)

        if args.zol_use_exp_weights:
            x = args.zol_weight_temp * logit
            x = x - x.max()
            w = torch.exp(x)
        else:
            w = F.softplus(logit)

        w = w / (w.mean() + 1e-8)
        if args.zol_weight_clip > 0:
            w = torch.clamp(w, max=args.zol_weight_clip)
            w = w / (w.mean() + 1e-8)

        return w, z_proj

    def get_loss(z_eval):
        w, z_proj = compute_weights(z_eval)

        local_rewards = rewards
        if args.zol_center_rewards:
            local_rewards = local_rewards - local_rewards.mean()
        if local_rewards.shape != w.shape:
            local_rewards = local_rewards.view_as(w)

        if args.zol_self_normalized_obj:
            J = torch.sum(w * local_rewards) / (torch.sum(w) + 1e-8)
        else:
            J = torch.mean(w * local_rewards)

        chi2 = torch.mean((w - 1.0) ** 2)
        trust = torch.mean((z_proj - z0_proj) ** 2)

        obj = J - args.zol_chi2_coef * chi2 - args.zol_trust_l2_coef * trust
        return -obj

    with torch.no_grad():
        best_loss = get_loss(initial_z_device).item()
        best_z = initial_z_device.clone()

    z_opt = initial_z_device.clone().detach().to(device)
    z_opt.requires_grad_(True)
    optimizer = torch.optim.Adam([z_opt], lr=args.zol_lr)

    patience_counter = 0
    for step in range(args.zol_steps):
        optimizer.zero_grad()
        loss = get_loss(z_opt)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            z_opt.copy_(model.project_z(z_opt.unsqueeze(0)).squeeze(0))

        current_loss = float(loss.item())
        if current_loss < best_loss - 1e-8:
            best_loss = current_loss
            best_z = z_opt.clone().detach()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= args.zol_steps:
            break

    return model.project_z(best_z.unsqueeze(0)).squeeze(0).detach()


def run_task(args, model, rb, env_cfg, task):
    relabel = env_cfg.model_copy(update={"task": task}).get_relabel_fn(task)
    batch = rb["train"].sample(args.num_inference_samples)
    rewards_raw = relabel(batch["next"]["physics"].cpu().numpy(), batch["action"].cpu().numpy()).reshape(-1)
    next_obs = batch["next"]["observation"].to(args.device)
    rewards = torch.tensor(rewards_raw, dtype=torch.float32, device=args.device)

    z_ls = model.reward_inference(next_obs=next_obs, reward=(rewards + args.shift_reward).reshape(-1, 1)).reshape(-1)

    eval_env, _ = env_cfg.model_copy(update={"task": task}).build()

    print("    Running ZOL latent search...", flush=True)
    z_zol = zol_latent_search(model, eval_env, next_obs, rewards + args.shift_reward, z_ls, args)

    print("    Evaluating Baseline (z_LS)...", flush=True)
    sr_ls = evaluation.roll(eval_env, model, z_ls.reshape(1, -1), args.eval_episodes)

    print("    Evaluating ZOL...", flush=True)
    sr_zol = evaluation.roll(eval_env, model, z_zol.reshape(1, -1), args.eval_episodes)

    eval_env.close()

    cos_sim = float(torch.cosine_similarity(z_ls.reshape(1, -1), z_zol.reshape(1, -1)))
    short = task.split("singletask-")[-1]
    print(f"  [{short}] Baseline={sr_ls:.3f}  ZOL={sr_zol:.3f}  cos(ls,zol)={cos_sim:.3f}", flush=True)

    row = {
        "task": task,
        "ls": sr_ls,
        "zol": sr_zol,
        "cos_ls_zol": cos_sim,
    }

    if args.bls_on_zol:
        thr = float(rewards_raw.max()) - evaluation.GOAL_EPS
        goal_mask = torch.from_numpy(rewards_raw >= thr)
        extra = []
        if int(goal_mask.sum()) < args.min_goal_count:
            relabel = env_cfg.model_copy(update={"task": task}).get_relabel_fn(task)
            extra, _ = _collect_goal_obs(args, rb, relabel, float(rewards_raw.max()), int(goal_mask.sum()))
        with torch.no_grad():
            phi = evaluation.features(model, next_obs)
            phi_goal = phi[goal_mask]
            if extra:
                phi_goal = torch.cat([phi_goal] + [evaluation.features(model, e) for e in extra], dim=0)
            phi_neg = phi[~goal_mask]
        row["goal_count"] = int(phi_goal.shape[0])
        if phi_neg.shape[0] == 0 or phi_goal.shape[0] < args.min_goal_count:
            row.update(bls=sr_zol, best="fallback", cos_zol_bls=1.0, screen={})
            return row
        zs, _ = bls_candidates(model, phi_goal, phi_neg, phi, z_zol, args)
        eval_env2, _ = env_cfg.model_copy(update={"task": task}).build()
        screen = {n: evaluation.roll(eval_env2, model, z.reshape(1, -1), args.screen_episodes) for n, z in zs.items()}
        best = max(screen, key=screen.get)
        print(f"    Evaluating BLS@ZOL ({best})...", flush=True)
        sr_bls = evaluation.roll(eval_env2, model, zs[best].reshape(1, -1), args.eval_episodes)
        eval_env2.close()
        row.update(
            bls=sr_bls,
            best=best,
            screen=screen,
            cos_zol_bls=float(torch.cosine_similarity(zs[best].reshape(1, -1), z_zol.reshape(1, -1))),
            cos_ls_bls=float(torch.cosine_similarity(zs[best].reshape(1, -1), z_ls.reshape(1, -1))),
        )
        print(f"  [{short}] BLS@ZOL={sr_bls:.3f}  cos(zol,bls)={row['cos_zol_bls']:.3f}", flush=True)
    return row


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"Loading checkpoint: {args.checkpoint}", flush=True)
    model = evaluation.load_agent("fb", args.checkpoint, args.device)._model
    rb = evaluation.build_buffer(
        args.domain,
        args.data_path,
        buffer_type=args.buffer_type,
        load_n_episodes=args.load_n_episodes,
        num_workers=args.num_workers,
        batch_size=args.num_inference_samples,
    )
    env_cfg = evaluation.env_config(args.domain, ALL_TASKS[args.domain][0])
    tasks = ALL_TASKS[args.domain]
    if args.task_idx >= 0:
        tasks = [tasks[args.task_idx]]

    print(f"Running evaluation on {len(tasks)} tasks x {args.eval_episodes} episodes", flush=True)
    results = []
    for task in tasks:
        short = task.split("singletask-")[-1]
        print(f"\n{'=' * 50}\nTask: {short}\n{'=' * 50}", flush=True)
        res = run_task(args, model, rb, env_cfg, task)
        results.append(res)

    if len(results) > 1:
        mean_ls = np.mean([r["ls"] for r in results])
        mean_zol = np.mean([r["zol"] for r in results])
        print(f"\n==== Mean over {len(results)} tasks ====", flush=True)
        print(f"  Baseline (z_LS): {mean_ls:.3f}", flush=True)
        print(f"  ZOL:             {mean_zol:.3f}", flush=True)

    if args.result_json:
        os.makedirs(os.path.dirname(args.result_json) or ".", exist_ok=True)
        with open(args.result_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.result_json}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
