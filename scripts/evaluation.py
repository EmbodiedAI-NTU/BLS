import json
from pathlib import Path

import numpy as np
import torch

from metamotivo.agents.fb.agent import FBAgent
from metamotivo.agents.fb.flow_bc.agent import FBFlowBCAgent
from metamotivo.agents.hilp.agent import HilpAgent
from metamotivo.agents.hilp.flow_bc.agent import HilpFlowBCAgent
from metamotivo.agents.icvf.agent import ICVFAgent
from metamotivo.agents.icvf.flow_bc.agent import ICVFFlowBCAgent
from metamotivo.agents.laplacian.flow_bc.agent import LaplacianFlowBCAgent
from metamotivo.agents.td_jepa.agent import TDJEPAAgent
from metamotivo.agents.td_jepa.flow_bc.agent import TDJEPAFlowBCAgent
from metamotivo.envs.utils.rollout import rollout
from task_features import task_features
from metamotivo.nn_models import eval_mode

GOAL_EPS = 1e-6

AGENTS = {
    "fb": FBFlowBCAgent,
    "hilp": HilpFlowBCAgent,
    "icvf": ICVFFlowBCAgent,
    "laplacian": LaplacianFlowBCAgent,
    "tdjepa": TDJEPAFlowBCAgent,
    "fb_base": FBAgent,
    "hilp_base": HilpAgent,
    "icvf_base": ICVFAgent,
    "tdjepa_base": TDJEPAAgent,
}


def _load_model_only(cls, path, device):
    import pickle

    import safetensors.torch

    path = Path(path)
    cfg = json.load(open(path / "config.json"))
    cfg["model"]["device"] = device
    with (path / "init_kwargs.pkl").open("rb") as f:
        kwargs = pickle.load(f)
    agent = cls.config_class(**cfg).build(kwargs["obs_space"], kwargs["action_dim"])
    safetensors.torch.load_model(agent._model, path / "model/model.safetensors", device=device)
    return agent


def load_agent(kind: str, checkpoint: str, device: str = "cuda"):
    cls = AGENTS[kind]
    try:
        agent = cls.load(checkpoint, device=device)
    except ValueError:
        agent = _load_model_only(cls, checkpoint, device)
    agent._model.eval()
    return agent


def episode_flags(infos):
    return [bool(any(s.get("success", False) for s in i)) for i in infos]


def roll(env, model, z, n, metric="success"):
    with torch.no_grad(), eval_mode(model):
        stats, infos = rollout(env, agent=model, num_episodes=n, ctx=z.reshape(1, -1))
    return float(np.mean(episode_flags(infos))) if metric == "success" else float(np.mean(stats["reward"]))


def roll_both(env, model, z, n):
    with torch.no_grad(), eval_mode(model):
        stats, infos = rollout(env, agent=model, num_episodes=n, ctx=z.reshape(1, -1))
    return float(np.mean(episode_flags(infos))), float(np.mean(stats["reward"]))


def z_ls(model, next_obs, rewards, shift=0.0):
    r = torch.as_tensor(rewards + shift, dtype=torch.float32, device=next_obs.device)
    return model.reward_inference(next_obs=next_obs, reward=r.reshape(-1, 1)).reshape(-1)


def goal_mask(rewards, split="max", quantile=0.1):
    thr = float(rewards.max()) - GOAL_EPS if split == "max" else float(np.quantile(rewards, 1.0 - quantile))
    return rewards >= thr, thr


def features(model, obs):
    with torch.no_grad():
        return task_features(model, obs)


def build_buffer(
    domain,
    data_path,
    *,
    env_type="ogbench",
    obs_type="state",
    buffer_type="parallel",
    load_n_episodes=1000,
    num_workers=8,
    batch_size=10_000,
    frame_stack=1,
    buffer_device="cpu",
):
    if env_type == "ogbench":
        from metamotivo.data_loading.ogbench import OGBenchDataConfig

        cfg = OGBenchDataConfig(
            name="ogbench",
            domain=domain,
            dataset_root=data_path,
            obs_type=obs_type,
            buffer_type=buffer_type,
            future=0.99,
            load_n_episodes=load_n_episodes,
            num_workers=num_workers,
        )
    else:
        from metamotivo.data_loading.dmc import DMCDataConfig

        cfg = DMCDataConfig(
            name="dmc",
            domain=domain,
            dataset_root=data_path,
            obs_type=obs_type,
            buffer_type=buffer_type,
            future=0.99,
            load_n_episodes=load_n_episodes,
            num_workers=num_workers,
        )
    return cfg.build(buffer_device=buffer_device, batch_size=batch_size, frame_stack=frame_stack)


def all_tasks(domain, env_type="ogbench"):
    if env_type == "ogbench":
        from metamotivo.envs.ogbench import ALL_TASKS
    else:
        from metamotivo.envs.dmc_tasks import ALL_TASKS
    return ALL_TASKS[domain]


def env_config(domain, task, *, env_type="ogbench", obs_type="state", frame_stack=1):
    if env_type == "ogbench":
        from metamotivo.envs.ogbench import OGBenchEnvConfig

        return OGBenchEnvConfig(domain=domain, task=task, obs_type=obs_type, frame_stack=frame_stack)
    from metamotivo.envs.dmc import DMCEnvConfig

    return DMCEnvConfig(domain=domain, task=task)


def dmc_relabel(domain, task, physics, actions):
    import mujoco

    from metamotivo.envs.dmc_tasks import dmc as dmc_make

    env = dmc_make.make(f"{domain}_{task}")
    out = np.empty(len(physics), dtype=np.float64)
    for i in range(len(physics)):
        with env._physics.reset_context():
            env._physics.set_state(physics[i])
            env._physics.set_control(actions[i])
        mujoco.mj_forward(env._physics.model.ptr, env._physics.data.ptr)
        mujoco.mj_fwdPosition(env._physics.model.ptr, env._physics.data.ptr)
        mujoco.mj_sensorVel(env._physics.model.ptr, env._physics.data.ptr)
        mujoco.mj_subtreeVel(env._physics.model.ptr, env._physics.data.ptr)
        out[i] = env._task.get_reward(env._physics)
    return out


def batch_rewards(batch, env_cfg, task, domain=None, env_type="ogbench"):
    physics = batch["next"]["physics"].cpu().numpy()
    actions = batch["action"].cpu().numpy()
    if env_type == "ogbench":
        return env_cfg.model_copy(update={"task": task}).get_relabel_fn(task)(physics, actions).reshape(-1)
    return dmc_relabel(domain, task, physics, actions)
