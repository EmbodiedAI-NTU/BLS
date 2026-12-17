import dataclasses
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro

from scripts import evaluation


def make_psi_fn(model):
    if hasattr(model, "_forward_map"):

        def psi(obs, z, action):
            with torch.no_grad():
                left = model._left_encoder(model._fw_encoder(model._normalize(obs)))
            return model._forward_map(left, z, action)
    elif hasattr(model, "_psi_predictor"):

        def psi(obs, z, action):
            with torch.no_grad():
                enc = model.psi(obs)
            return model._psi_predictor(enc, z, action)
    elif hasattr(model, "_sf"):

        def psi(obs, z, action):
            with torch.no_grad():
                left = model._left_encoder(model._sf_encoder(model._normalize(obs)))
            return model._sf(left, z, action)
    else:
        raise ValueError(f"no known forward map on {type(model).__name__}")

    def wrapped(obs, z, action):
        out = psi(obs, z, action)
        return out.mean(0) if out.ndim == 3 else out

    return wrapped


class ResidualCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        layers, d = [], obs_dim + action_dim
        for _ in range(num_layers - 1):
            layers += [nn.Linear(d, hidden_dim), nn.ReLU()]
            d = hidden_dim
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, obs, action):
        return self.net(torch.cat([obs, action], dim=-1))


def _soft_update(src, tgt, tau):
    for p, tp in zip(src.parameters(), tgt.parameters()):
        tp.data.copy_(tau * p.data + (1 - tau) * tp.data)


def rela_adapt(model, psi_fn, env, z_r, args, obs_dim, action_dim):
    dev = args.device
    z_r = z_r.detach().reshape(1, -1).to(dev)
    q1, q2 = ResidualCritic(obs_dim, action_dim).to(dev), ResidualCritic(obs_dim, action_dim).to(dev)
    t1, t2 = ResidualCritic(obs_dim, action_dim).to(dev), ResidualCritic(obs_dim, action_dim).to(dev)
    t1.load_state_dict(q1.state_dict()), t2.load_state_dict(q2.state_dict())
    t1.requires_grad_(False), t2.requires_grad_(False)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.rela_lr_q)

    z = z_r.clone().detach().requires_grad_(True)
    opt_z = torch.optim.Adam([z], lr=args.rela_lr_z)

    buf, gamma, steps = [], args.discount, 0
    for _ in range(args.adapt_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            with torch.no_grad():
                a = model.act(torch.as_tensor(obs, device=dev, dtype=torch.float32)[None], z.detach())
            obs2, r, term, trunc, _ = env.step(a.cpu().numpy()[0])
            done = term or trunc
            buf.append((obs, a.cpu().numpy()[0], r, obs2, float(done)))
            obs = obs2
            if len(buf) < args.rela_batch:
                continue
            idx = np.random.choice(len(buf), args.rela_batch)
            s, a_b, r_b, s2, d_b = (
                torch.as_tensor(np.array([buf[i][k] for i in idx]), device=dev, dtype=torch.float32) for k in range(5)
            )
            r_b, d_b = r_b.unsqueeze(1), d_b.unsqueeze(1)
            zb = z.detach().expand(args.rela_batch, -1)

            with torch.no_grad():
                a2 = model.act(s2, zb)
                v_base = (psi_fn(s2, zb, a2) * z_r).sum(-1, keepdim=True)
                v_res = torch.min(t1(s2, a2), t2(s2, a2))
                target = r_b + gamma * (1 - d_b) * (v_base + v_res)
            with torch.no_grad():
                q_base = (psi_fn(s, zb, a_b) * z_r).sum(-1, keepdim=True)
            loss_q = F.mse_loss(q_base + q1(s, a_b), target) + F.mse_loss(q_base + q2(s, a_b), target)
            opt_q.zero_grad()
            loss_q.backward()
            opt_q.step()

            a_z = model.act(s, z.expand(args.rela_batch, -1))
            obj = (psi_fn(s, z.expand(args.rela_batch, -1), a_z) * z_r).sum(-1, keepdim=True) + torch.min(
                q1(s, a_z), q2(s, a_z)
            )
            opt_z.zero_grad()
            (-obj.mean()).backward()
            opt_z.step()
            with torch.no_grad():
                z.copy_(model.project_z(z))
            _soft_update(q1, t1, args.rela_tau), _soft_update(q2, t2, args.rela_tau)
            steps += 1
    return z.detach().reshape(-1), {"grad_steps": steps, "transitions": len(buf)}


def lola_adapt(model, psi_fn, env, z_r, args):
    dev = args.device
    z_r = z_r.detach().reshape(1, -1).to(dev)
    mu = z_r.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([mu], lr=args.lola_lr_mu)
    gamma, n_roll = args.discount, 0

    for _ in range(args.adapt_episodes):
        zs = model.project_z(mu + torch.randn(args.lola_k_samples, mu.shape[-1], device=dev) * args.lola_sigma)
        returns = []
        for i in range(args.lola_k_samples):
            zi = zs[i].unsqueeze(0)
            obs, _ = env.reset()
            g, t = 0.0, 0
            for t in range(args.lola_n_lookahead):
                with torch.no_grad():
                    a = model.act(torch.as_tensor(obs, device=dev, dtype=torch.float32)[None], zi)
                obs, r, term, trunc, _ = env.step(a.cpu().numpy()[0])
                g += (gamma**t) * r
                if term or trunc:
                    break
            n_roll += 1
            with torch.no_grad():
                o_t = torch.as_tensor(obs, device=dev, dtype=torch.float32)[None]
                boot = (psi_fn(o_t, zi, model.act(o_t, zi)) * z_r).sum()
            returns.append(g + (gamma ** (t + 1)) * boot.item())

        ret = torch.tensor(returns, device=dev, dtype=torch.float32)

        adv = ret - (ret.sum() - ret) / max(1, args.lola_k_samples - 1) if args.lola_k_samples > 1 else ret
        logp = torch.distributions.Normal(mu, args.lola_sigma).log_prob(zs).sum(-1)
        opt.zero_grad()
        (-(logp * adv.detach()).mean()).backward()
        opt.step()
        with torch.no_grad():
            mu.copy_(model.project_z(mu))
    return mu.detach().reshape(-1), {"rollouts": n_roll, "lookahead": args.lola_n_lookahead}


@dataclasses.dataclass
class Args:
    checkpoint: str
    agent: str = "fb"
    data_path: str = "data"
    domain: str = "antmaze-large-navigate-v0"
    obs_type: str = "state"
    buffer_type: str = "parallel"
    load_n_episodes: int = 1_000
    frame_stack: int = 1
    num_inference_samples: int = 10_000
    num_workers: int = 8
    shift_reward: float = 1.0

    discount: float = -1.0
    device: str = "cuda"
    task_idx: int = -1
    methods: tuple[str, ...] = ("rela", "lola")
    adapt_episodes: int = 20
    eval_episodes: int = 50
    rela_lr_z: float = 1e-4
    rela_lr_q: float = 1e-4
    rela_batch: int = 1024
    rela_tau: float = 0.005
    lola_lr_mu: float = 0.05
    lola_n_lookahead: int = 100
    lola_k_samples: int = 10
    lola_sigma: float = 0.1
    seed: int = 0
    result_json: str = ""


def main(args: Args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    agent = evaluation.load_agent(args.agent, args.checkpoint, args.device)
    model = agent._model
    psi_fn = make_psi_fn(model)

    if args.discount < 0:
        args = dataclasses.replace(args, discount=float(agent.cfg.train.discount))
    print(
        f"agent={args.agent} discount={args.discount} buffer={args.buffer_type} "
        f"adapt_episodes={args.adapt_episodes} eval_episodes={args.eval_episodes}",
        flush=True,
    )

    rb = evaluation.build_buffer(
        args.domain,
        args.data_path,
        obs_type=args.obs_type,
        buffer_type=args.buffer_type,
        load_n_episodes=args.load_n_episodes,
        num_workers=args.num_workers,
        batch_size=args.num_inference_samples,
        frame_stack=args.frame_stack,
    )

    env_cfg = evaluation.env_config(
        args.domain, evaluation.all_tasks(args.domain)[0], obs_type=args.obs_type, frame_stack=args.frame_stack
    )
    tasks = evaluation.all_tasks(args.domain)
    tasks = [tasks[args.task_idx]] if args.task_idx >= 0 else tasks

    results = []
    for task in tasks:
        short = task.split("singletask-")[-1]
        cfg_t = env_cfg.model_copy(update={"task": task})
        batch = rb["train"].sample(args.num_inference_samples)
        rewards = evaluation.batch_rewards(batch, cfg_t, task)
        next_obs = batch["next"]["observation"].to(args.device)
        z_ls = evaluation.z_ls(model, next_obs, rewards, args.shift_reward)

        env, _ = cfg_t.build()
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        zs, diagnostics = {"ls": z_ls}, {}
        if "rela" in args.methods:
            zs["rela"], diagnostics["rela"] = rela_adapt(model, psi_fn, env, z_ls, args, obs_dim, action_dim)
        if "lola" in args.methods:
            zs["lola"], diagnostics["lola"] = lola_adapt(model, psi_fn, env, z_ls, args)

        for name, z in zs.items():
            if name == "ls":
                continue
            diagnostics.setdefault(name, {})
            diagnostics[name]["cos_to_ls"] = float(torch.cosine_similarity(z.reshape(1, -1), z_ls.reshape(1, -1)))
            diagnostics[name]["norm_ratio"] = float(z.norm() / z_ls.norm().clamp_min(1e-8))

        row = {"task": task, "diagnostics": diagnostics}
        for name, z in zs.items():
            row[name], row[f"{name}_return"] = evaluation.roll_both(env, model, z, args.eval_episodes)
        env.close()
        results.append(row)
        parts = " | ".join(f"{n}={100 * row[n]:.1f}" for n in zs)
        print(f"  [{short}] {parts}", flush=True)

    if args.result_json:
        os.makedirs(os.path.dirname(args.result_json) or ".", exist_ok=True)
        payload = {
            "results": results,
            "interaction_budget": {
                "rela_episodes": args.adapt_episodes if "rela" in args.methods else 0,
                "lola_rollouts": args.adapt_episodes * args.lola_k_samples if "lola" in args.methods else 0,
                "lola_lookahead_steps": args.lola_n_lookahead,
                "eval_episodes": args.eval_episodes,
            },
        }
        with open(args.result_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"wrote {args.result_json}", flush=True)

    if len(results) > 1:
        names = [n for n in ("ls", "rela", "lola") if n in results[0]]
        summary = "  ".join(f"{n}={100 * np.mean([r[n] for r in results]):.2f}" for n in names)
        print(f"\n==== mean over {len(results)} tasks ====  {summary}", flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
